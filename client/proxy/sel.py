import asyncio
import json
import os
import re
import secrets
import shutil
import string
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import httpx
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.proxy import Proxy, ProxyType


# ============================================================
# Configuration
# ============================================================

CONCURRENCY = 5

TARGET_URL = "https://console.socks5.io"

# SOCKS5 proxy
PROXY_HOST = "127.0.0.1"
PROXY_PORT = 1080

# Optional SOCKS5 authentication
PROXY_USERNAME = os.getenv("SOCKS5_USERNAME")
PROXY_PASSWORD = os.getenv("SOCKS5_PASSWORD")

HEADLESS = False

# Mail.tm
MAILTM_API = "https://api.mail.tm"

# Mail.tm documents 8 requests/sec/IP.
# Keep a small margin.
MAILTM_QPS = 7

ACCOUNTS_FILE = Path("accounts.json")

# Email polling
EMAIL_TIMEOUT = 120
EMAIL_POLL_INTERVAL = 3


# ============================================================
# Regex
# ============================================================

SIX_DIGIT_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")


# ============================================================
# Thread-safe rate limiter
# ============================================================

class RateLimiter:
    def __init__(self, max_requests: int, period: float = 1.0):
        self.max_requests = max_requests
        self.period = period
        self.timestamps = deque()
        self.lock = asyncio.Lock()

    async def acquire(self):
        async with self.lock:
            while True:
                now = time.monotonic()

                while (
                    self.timestamps
                    and now - self.timestamps[0] >= self.period
                ):
                    self.timestamps.popleft()

                if len(self.timestamps) < self.max_requests:
                    self.timestamps.append(now)
                    return

                sleep_for = self.period - (
                    now - self.timestamps[0]
                )

                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)


mailtm_limiter = RateLimiter(MAILTM_QPS)


# ============================================================
# Account helpers
# ============================================================

accounts_lock = asyncio.Lock()


def generate_username(length: int = 14) -> str:
    alphabet = string.ascii_lowercase + string.digits

    return (
        "pw"
        + "".join(
            secrets.choice(alphabet)
            for _ in range(length)
        )
    )


def generate_password(length: int = 24) -> str:
    alphabet = (
        string.ascii_letters
        + string.digits
        + "!@#$%^&*"
    )

    return "".join(
        secrets.choice(alphabet)
        for _ in range(length)
    )


def load_existing_accounts() -> list[dict]:
    if not ACCOUNTS_FILE.exists():
        return []

    try:
        with ACCOUNTS_FILE.open(
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        if isinstance(data, list):
            return data

    except (
        json.JSONDecodeError,
        OSError,
    ):
        pass

    return []


async def save_account(account: dict):
    async with accounts_lock:
        accounts = load_existing_accounts()
        accounts.append(account)

        tmp_file = ACCOUNTS_FILE.with_suffix(
            ".tmp"
        )

        with tmp_file.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                accounts,
                f,
                ensure_ascii=False,
                indent=2,
            )

        tmp_file.replace(ACCOUNTS_FILE)


# ============================================================
# Mail.tm HTTP
# ============================================================

async def mailtm_request(
    client: httpx.AsyncClient,
    method: str,
    endpoint: str,
    *,
    headers: dict | None = None,
    json_data: dict | None = None,
    retries: int = 5,
) -> httpx.Response:

    url = f"{MAILTM_API}{endpoint}"

    for attempt in range(retries):
        await mailtm_limiter.acquire()

        try:
            response = await client.request(
                method,
                url,
                headers=headers,
                json=json_data,
                timeout=30.0,
            )

        except httpx.HTTPError as exc:
            if attempt >= retries - 1:
                raise

            delay = min(
                2 ** attempt,
                8,
            )

            print(
                f"[Mail.tm] HTTP error: {exc}; "
                f"retrying in {delay}s"
            )

            await asyncio.sleep(delay)
            continue

        if response.status_code == 429:
            delay = 1.2 + (
                attempt * 0.5
            )

            print(
                "[Mail.tm] 429 rate limit; "
                f"retrying in {delay:.1f}s"
            )

            await asyncio.sleep(delay)
            continue

        if response.status_code >= 400:
            try:
                detail = response.json()
            except Exception:
                detail = response.text

            raise RuntimeError(
                f"Mail.tm {method} {endpoint} "
                f"failed with "
                f"{response.status_code}: "
                f"{detail}"
            )

        return response

    raise RuntimeError(
        f"Mail.tm request failed after "
        f"{retries} retries: "
        f"{method} {endpoint}"
    )


async def get_domain(
    client: httpx.AsyncClient,
) -> str:

    response = await mailtm_request(
        client,
        "GET",
        "/domains",
    )

    data = response.json()

    domains = data.get(
        "hydra:member",
        [],
    )

    if not domains:
        raise RuntimeError(
            "No Mail.tm domains returned."
        )

    for item in domains:
        if item.get(
            "isActive",
            True,
        ):
            return item["domain"]

    raise RuntimeError(
        "No active Mail.tm domain found."
    )


async def create_mailtm_account(
    client: httpx.AsyncClient,
    domain: str,
) -> dict:

    username = generate_username()
    password = generate_password()

    address = f"{username}@{domain}"

    # --------------------------------------------------------
    # Create account
    # --------------------------------------------------------

    response = await mailtm_request(
        client,
        "POST",
        "/accounts",
        headers={
            "Content-Type": "application/json",
        },
        json_data={
            "address": address,
            "password": password,
        },
    )

    account_data = response.json()

    # --------------------------------------------------------
    # Get token
    # --------------------------------------------------------

    response = await mailtm_request(
        client,
        "POST",
        "/token",
        headers={
            "Content-Type": "application/json",
        },
        json_data={
            "address": address,
            "password": password,
        },
    )

    token_data = response.json()

    return {
        "id": account_data.get("id"),
        "email": address,
        "password": password,
        "token": token_data["token"],
        "created_at": account_data.get(
            "createdAt"
        ),
    }


# ============================================================
# Mail.tm message handling
# ============================================================

async def fetch_messages(
    client: httpx.AsyncClient,
    token: str,
) -> list[dict]:

    response = await mailtm_request(
        client,
        "GET",
        "/messages",
        headers={
            "Authorization": (
                f"Bearer {token}"
            ),
        },
    )

    data = response.json()

    return data.get(
        "hydra:member",
        [],
    )


async def fetch_message(
    client: httpx.AsyncClient,
    token: str,
    message_id: str,
) -> dict:

    response = await mailtm_request(
        client,
        "GET",
        f"/messages/{message_id}",
        headers={
            "Authorization": (
                f"Bearer {token}"
            ),
        },
    )

    return response.json()


def parse_created_at(
    value: str,
) -> datetime:

    if not value:
        return datetime.min.replace(
            tzinfo=timezone.utc
        )

    value = value.replace(
        "Z",
        "+00:00",
    )

    dt = datetime.fromisoformat(value)

    if dt.tzinfo is None:
        dt = dt.replace(
            tzinfo=timezone.utc
        )

    return dt


def extract_six_digit_code(
    message: dict,
) -> str | None:

    # --------------------------------------------------------
    # Search plain text first
    # --------------------------------------------------------

    text = message.get(
        "text"
    ) or ""

    match = SIX_DIGIT_RE.search(
        text
    )

    if match:
        return match.group(0)

    # --------------------------------------------------------
    # Search HTML
    # --------------------------------------------------------

    html = message.get(
        "html"
    ) or ""

    if isinstance(html, list):
        html = "\n".join(
            str(item)
            for item in html
        )

    match = SIX_DIGIT_RE.search(
        str(html)
    )

    if match:
        return match.group(0)

    return None


async def get_latest_message_with_code(
    client: httpx.AsyncClient,
    token: str,
) -> dict | None:

    messages = await fetch_messages(
        client,
        token,
    )

    if not messages:
        return None

    # Newest message first.
    messages.sort(
        key=lambda message: parse_created_at(
            message.get(
                "createdAt",
                "",
            )
        ),
        reverse=True,
    )

    latest = messages[0]

    full_message = await fetch_message(
        client,
        token,
        latest["id"],
    )

    code = extract_six_digit_code(
        full_message
    )

    if not code:
        return None

    return {
        "id": full_message.get(
            "id"
        ),
        "from": full_message.get(
            "from",
            {},
        ),
        "to": full_message.get(
            "to",
            [],
        ),
        "subject": full_message.get(
            "subject",
            "",
        ),
        "created_at": full_message.get(
            "createdAt"
        ),
        "code": code,
        "text": full_message.get(
            "text",
            "",
        ),
    }


async def wait_for_latest_code(
    client: httpx.AsyncClient,
    token: str,
    *,
    timeout: float = EMAIL_TIMEOUT,
    interval: float = EMAIL_POLL_INTERVAL,
) -> str | None:

    deadline = (
        asyncio.get_running_loop().time()
        + timeout
    )

    while (
        asyncio.get_running_loop().time()
        < deadline
    ):
        try:
            result = (
                await get_latest_message_with_code(
                    client,
                    token,
                )
            )

            if result:
                return result["code"]

        except Exception as exc:
            print(
                f"[Mail.tm] "
                f"Fetch error: {exc}"
            )

        await asyncio.sleep(interval)

    return None


# ============================================================
# Selenium
# ============================================================

def build_selenium_proxy() -> Proxy | None:

    if not PROXY_HOST or not PROXY_PORT:
        return None

    proxy = Proxy()

    proxy.proxy_type = (
        ProxyType.MANUAL
    )

    proxy.socks_proxy = (
        f"{PROXY_HOST}:{PROXY_PORT}"
    )

    proxy.socks_version = 5

    if PROXY_USERNAME:
        try:
            proxy.socks_username = (
                PROXY_USERNAME
            )
        except Exception:
            pass

    if PROXY_PASSWORD:
        try:
            proxy.socks_password = (
                PROXY_PASSWORD
            )
        except Exception:
            pass

    return proxy


from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager


def create_driver(profile_dir: str) -> webdriver.Chrome:
    options = Options()

    if HEADLESS:
        options.add_argument("--headless=new")

    options.add_argument(
        f"--user-data-dir={profile_dir}"
    )

    options.add_argument("--no-first-run")
    options.add_argument("--no-default-browser-check")
    options.add_argument("--disable-application-cache")
    options.add_argument("--disable-session-crashed-bubble")
    options.add_argument("--disable-popup-blocking")

    proxy = build_selenium_proxy()

    if proxy is not None:
        options.proxy = proxy

    service = Service(
        ChromeDriverManager().install()
    )

    driver = webdriver.Chrome(
        service=service,
        options=options,
    )

    driver.set_page_load_timeout(60)

    return driver

def run_browser_sync(
    browser_id: int,
    account: dict,
) -> None:

    profile_dir = tempfile.mkdtemp(
        prefix=(
            f"selenium_browser_"
            f"{browser_id}_"
        )
    )

    driver = None

    try:
        print(
            f"[Browser {browser_id}] "
            f"Starting: "
            f"{account['email']}"
        )

        driver = create_driver(
            profile_dir
        )

        driver.get(
            TARGET_URL
        )

        print(
            f"[Browser {browser_id}] "
            f"Opened {TARGET_URL}"
        )

        # Keep browser alive.
        # Replace this with your own flow.
        time.sleep(30)

    except Exception as exc:
        print(
            f"[Browser {browser_id}] "
            f"ERROR: {exc}"
        )

    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass

        try:
            shutil.rmtree(
                profile_dir,
                ignore_errors=True,
            )
        except Exception:
            pass

        print(
            f"[Browser {browser_id}] "
            f"Closed"
        )


async def run_browser(
    browser_id: int,
    account: dict,
):
    await asyncio.to_thread(
        run_browser_sync,
        browser_id,
        account,
    )


# ============================================================
# Optional combined browser + email handler
# ============================================================

async def run_account(
    browser_id: int,
    account: dict,
    mail_client: httpx.AsyncClient,
):

    profile_dir = tempfile.mkdtemp(
        prefix=(
            f"selenium_browser_"
            f"{browser_id}_"
        )
    )

    driver = None

    try:
        print(
            f"[Browser {browser_id}] "
            f"Starting: "
            f"{account['email']}"
        )

        driver = await asyncio.to_thread(
            create_driver,
            profile_dir,
        )

        await asyncio.to_thread(
            driver.get,
            TARGET_URL,
        )

        print(
            f"[Browser {browser_id}] "
            f"Opened {TARGET_URL}"
        )

        # ----------------------------------------------------
        # Fetch latest email + 6 digit code
        # ----------------------------------------------------

        code = await wait_for_latest_code(
            mail_client,
            account["token"],
            timeout=EMAIL_TIMEOUT,
            interval=EMAIL_POLL_INTERVAL,
        )

        if code:
            print(
                f"[Browser {browser_id}] "
                f"{account['email']} -> "
                f"{code}"
            )

            # The code is now available as `code`.
            #
            # Example:
            #
            # element = driver.find_element(
            #     "css selector",
            #     "input[name='code']",
            # )
            #
            # element.send_keys(code)

        else:
            print(
                f"[Browser {browser_id}] "
                f"{account['email']} -> "
                f"no 6-digit code"
            )

        # Keep browser open.
        await asyncio.sleep(30)

    except Exception as exc:
        print(
            f"[Browser {browser_id}] "
            f"ERROR: {exc}"
        )

    finally:
        if driver is not None:
            try:
                await asyncio.to_thread(
                    driver.quit
                )
            except Exception:
                pass

        try:
            shutil.rmtree(
                profile_dir,
                ignore_errors=True,
            )
        except Exception:
            pass

        print(
            f"[Browser {browser_id}] "
            f"Closed"
        )


# ============================================================
# Main
# ============================================================

async def main():

    print(
        f"Creating {CONCURRENCY} "
        f"Mail.tm accounts..."
    )

    async with httpx.AsyncClient() as client:

        # One /domains request.
        domain = await get_domain(
            client
        )

        print(
            f"[Mail.tm] Domain: {domain}"
        )

        # One Mail.tm account for each
        # browser instance.
        account_tasks = [
            create_mailtm_account(
                client,
                domain,
            )
            for _ in range(
                CONCURRENCY
            )
        ]

        accounts = await asyncio.gather(
            *account_tasks
        )

        # Save accounts immediately.
        for index, account in enumerate(
            accounts,
            start=1,
        ):
            await save_account(
                account
            )

            print(
                f"[Mail.tm] "
                f"Account {index}: "
                f"{account['email']}"
            )

        print(
            f"[Mail.tm] Saved "
            f"{len(accounts)} accounts "
            f"to {ACCOUNTS_FILE}"
        )

        # ----------------------------------------------------
        # One Selenium browser per account.
        # ----------------------------------------------------

        browser_tasks = [
            run_account(
                browser_id=index,
                account=account,
                mail_client=client,
            )
            for index, account in enumerate(
                accounts,
                start=1,
            )
        ]

        await asyncio.gather(
            *browser_tasks
        )


if __name__ == "__main__":
    asyncio.run(main())
