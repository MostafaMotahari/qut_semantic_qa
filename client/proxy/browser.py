import asyncio
import json
import os
import secrets
import string
import time
from collections import deque
from pathlib import Path

import httpx
from playwright.async_api import async_playwright

import re
from datetime import datetime, timezone

SIX_DIGIT_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")


async def fetch_messages(
    client: httpx.AsyncClient,
    token: str,
    page: int = 1,
) -> list[dict]:
    """
    Get messages for one Mail.tm account.
    """
    response = await mailtm_request(
        client,
        "GET",
        "/messages",
        headers={
            "Authorization": f"Bearer {token}",
        },
        json_data=None,
    )

    data = response.json()

    return data.get("hydra:member", [])


async def fetch_message(
    client: httpx.AsyncClient,
    token: str,
    message_id: str,
) -> dict:
    """
    Get full message content.
    """
    response = await mailtm_request(
        client,
        "GET",
        f"/messages/{message_id}",
        headers={
            "Authorization": f"Bearer {token}",
        },
        json_data=None,
    )

    return response.json()


def parse_created_at(value: str) -> datetime:
    """
    Convert Mail.tm ISO timestamp to timezone-aware datetime.
    """
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)

    value = value.replace("Z", "+00:00")

    dt = datetime.fromisoformat(value)

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt


def extract_six_digit_code(message: dict) -> str | None:
    """
    Search the message body for a standalone 6-digit number.

    We search text first, then HTML.
    """
    text = message.get("text") or ""

    match = SIX_DIGIT_RE.search(text)

    if match:
        return match.group(0)

    html = message.get("html") or ""

    # Mail.tm can return html as a list.
    if isinstance(html, list):
        html = "\n".join(str(x) for x in html)

    match = SIX_DIGIT_RE.search(str(html))

    if match:
        return match.group(0)

    return None


async def get_latest_message_with_code(
    client: httpx.AsyncClient,
    token: str,
) -> dict | None:
    """
    Fetch the latest message and return it only when
    a 6-digit code can be extracted.
    """

    messages = await fetch_messages(
        client,
        token,
    )

    if not messages:
        return None

    # Newest first.
    messages.sort(
        key=lambda message: parse_created_at(
            message.get("createdAt", "")
        ),
        reverse=True,
    )

    latest = messages[0]

    full_message = await fetch_message(
        client,
        token,
        latest["id"],
    )

    code = extract_six_digit_code(full_message)

    if not code:
        return None

    return {
        "id": full_message["id"],
        "from": full_message.get("from", {}),
        "to": full_message.get("to", []),
        "subject": full_message.get("subject", ""),
        "created_at": full_message.get("createdAt"),
        "code": code,
        "text": full_message.get("text", ""),
    }


async def wait_for_latest_code(
    client: httpx.AsyncClient,
    token: str,
    *,
    timeout: float = 120,
    interval: float = 3,
) -> str | None:
    """
    Poll Mail.tm until a latest email containing a 6-digit
    code arrives, or timeout is reached.
    """

    deadline = asyncio.get_running_loop().time() + timeout

    while asyncio.get_running_loop().time() < deadline:

        try:
            result = await get_latest_message_with_code(
                client,
                token,
            )

            if result:
                return result["code"]

        except Exception as exc:
            print(f"[Mail.tm] Fetch error: {exc}")

        await asyncio.sleep(interval)

    return None

# ============================================================
# Configuration
# ============================================================

CONCURRENCY = 5

TARGET_URL = "https://console.socks5.io"

# SOCKS5 proxy for browsers
PROXY_HOST = "127.0.0.1"
PROXY_PORT = 10808

PROXY_USERNAME = os.getenv("SOCKS5_USERNAME")
PROXY_PASSWORD = os.getenv("SOCKS5_PASSWORD")

HEADLESS = False

MAILTM_API = "https://api.mail.tm"

# Mail.tm documents 8 requests/sec/IP.
# We intentionally use a small margin to reduce 429 responses.
MAILTM_QPS = 7.0

ACCOUNTS_FILE = Path("accounts.json")


# ============================================================
# Global Mail.tm rate limiter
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

                # Remove timestamps outside the rolling window.
                while self.timestamps and now - self.timestamps[0] >= self.period:
                    self.timestamps.popleft()

                if len(self.timestamps) < self.max_requests:
                    self.timestamps.append(now)
                    return

                sleep_for = self.period - (now - self.timestamps[0])

                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)


mailtm_limiter = RateLimiter(
    max_requests=int(MAILTM_QPS),
    period=1.0,
)


# ============================================================
# Helpers
# ============================================================

def generate_username(length: int = 14) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return (
        "pw"
        + "".join(secrets.choice(alphabet) for _ in range(length))
    )


def generate_password(length: int = 24) -> str:
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*"
    return "".join(secrets.choice(alphabet) for _ in range(length))


def load_existing_accounts() -> list[dict]:
    if not ACCOUNTS_FILE.exists():
        return []

    try:
        with ACCOUNTS_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return data

    except (json.JSONDecodeError, OSError):
        pass

    return []


accounts_lock = asyncio.Lock()


async def save_account(account: dict):
    async with accounts_lock:
        accounts = load_existing_accounts()
        accounts.append(account)

        tmp_file = ACCOUNTS_FILE.with_suffix(".tmp")

        with tmp_file.open("w", encoding="utf-8") as f:
            json.dump(
                accounts,
                f,
                ensure_ascii=False,
                indent=2,
            )

        tmp_file.replace(ACCOUNTS_FILE)


# ============================================================
# Mail.tm API
# ============================================================

async def mailtm_request(
    client: httpx.AsyncClient,
    method: str,
    endpoint: str,
    *,
    headers: dict | None = None,
    json_data: dict | None = None,
    retries: int = 5,
):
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
            if attempt == retries - 1:
                raise

            delay = min(2 ** attempt, 8)
            print(f"[Mail.tm] HTTP error: {exc}; retrying in {delay}s")
            await asyncio.sleep(delay)
            continue

        if response.status_code == 429:
            delay = 1.2 + attempt * 0.5

            print(
                f"[Mail.tm] 429 rate limit; "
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
                f"Mail.tm {method} {endpoint} failed "
                f"with {response.status_code}: {detail}"
            )

        return response

    raise RuntimeError(
        f"Mail.tm request failed after {retries} retries: "
        f"{method} {endpoint}"
    )


async def get_domain(client: httpx.AsyncClient) -> str:
    response = await mailtm_request(
        client,
        "GET",
        "/domains",
    )

    data = response.json()

    domains = data.get("hydra:member", [])

    if not domains:
        raise RuntimeError("No active Mail.tm domains returned.")

    # Pick the first active domain.
    for item in domains:
        if item.get("isActive", True):
            return item["domain"]

    raise RuntimeError("No active Mail.tm domain found.")


async def create_mailtm_account(
    client: httpx.AsyncClient,
    domain: str,
) -> dict:
    username = generate_username()
    password = generate_password()

    address = f"{username}@{domain}"

    # --------------------------------------------------------
    # 1. Create account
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

    account_id = account_data["id"]

    # --------------------------------------------------------
    # 2. Get bearer token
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

    token = token_data["token"]

    return {
        "id": account_id,
        "email": address,
        "password": password,
        "token": token,
        "created_at": account_data.get("createdAt"),
    }


# ============================================================
# Browser
# ============================================================

def build_proxy() -> dict:
    proxy = {
        "server": f"socks5://{PROXY_HOST}:{PROXY_PORT}",
    }

    if PROXY_USERNAME:
        proxy["username"] = PROXY_USERNAME

    if PROXY_PASSWORD:
        proxy["password"] = PROXY_PASSWORD

    return proxy


async def run_browser(
    playwright,
    browser_id: int,
    account: dict,
    mail_client: httpx.AsyncClient,
):
    email = account["email"]

    print(
        f"[Browser {browser_id}] "
        f"Starting for {email}"
    )

    browser = await playwright.chromium.launch(
        headless=HEADLESS,
        proxy=build_proxy(),
    )

    try:
        # New context => isolated cookies/session/localStorage.
        context = await browser.new_context(
            storage_state=None,
            service_workers="block",
        )

        page = await context.new_page()

        # Optional:
        # The test account email is available here if your own
        # test flow needs it.
        #
        # email = account["email"]

        await page.goto(
            TARGET_URL,
            wait_until="domcontentloaded",
            timeout=60_000,
        )

        print(
            f"[Browser {browser_id}] "
            f"Opened {TARGET_URL}"
        )

        # ----------------------------------------------------
        # Your legitimate QA/test actions can go here.
        # ----------------------------------------------------

        await page.wait_for_timeout(30_000)

    except Exception as exc:
        print(
            f"[Browser {browser_id}] ERROR: {exc}"
        )

    finally:
        await browser.close()

        print(
            f"[Browser {browser_id}] Closed"
        )


# ============================================================
# Main
# ============================================================

async def main():
    print(
        f"Creating {CONCURRENCY} Mail.tm accounts..."
    )

    async with httpx.AsyncClient() as client:
        # One /domains request for the whole run.
        domain = await get_domain(client)

        print(
            f"[Mail.tm] Using domain: {domain}"
        )

        # Create one email account per browser.
        #
        # The global limiter prevents us from exceeding
        # the configured Mail.tm request rate.
        account_tasks = [
            create_mailtm_account(
                client,
                domain,
            )
            for _ in range(CONCURRENCY)
        ]

        accounts = await asyncio.gather(
            *account_tasks
        )

    # Save accounts as soon as they're created.
    for index, account in enumerate(accounts, start=1):
        await save_account(account)

        print(
            f"[Mail.tm] Account {index}: "
            f"{account['email']}"
        )

    print(
        f"Saved {len(accounts)} accounts "
        f"to {ACCOUNTS_FILE}"
    )

    # --------------------------------------------------------
    # Start browsers only after all accounts exist.
    # --------------------------------------------------------

    async with async_playwright() as playwright:
        browser_tasks = [
            run_browser(
                playwright,
                browser_id=index,
                account=account,
            )
            for index, account in enumerate(accounts, start=1)
        ]

        await asyncio.gather(
            *browser_tasks
        )


if __name__ == "__main__":
    asyncio.run(main())

