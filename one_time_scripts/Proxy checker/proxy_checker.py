#!/usr/bin/env python3
"""
High-Performance Multi-Source Proxy Checker

Features:
- Reads proxies concurrently from multiple free proxy repositories and APIs (HTTP, HTTPS, SOCKS4, SOCKS5).
- Configurable concurrency via CLI argument (`--concurrency` / `-c`).
- Configurable timeout, protocol filtering, proxy limits, and custom sources.
- Resilient queue-based worker architecture.
- Periodic saving and graceful shutdown (preserves valid proxies on interrupt).
"""

import argparse
import asyncio
from dataclasses import dataclass
import random
import re
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import aiohttp
from aiohttp_socks import (
    ProxyConnector,
    ProxyError,
    ProxyConnectionError,
    ProxyTimeoutError,
)

# Default configuration values
DEFAULT_TEST_URL = "http://api.iplocate.io/ip"
DEFAULT_OUTPUT_FILE = "valid_proxies.txt"
DEFAULT_CONCURRENCY = 100
DEFAULT_TIMEOUT = 10.0
DEFAULT_RETRIES = 1
DEFAULT_WRITE_INTERVAL = 5

# Backwards compatibility constants
TEST_URL = DEFAULT_TEST_URL
OUTPUT_FILE = DEFAULT_OUTPUT_FILE
CONCURRENCY = DEFAULT_CONCURRENCY
TIMEOUT = DEFAULT_TIMEOUT
RETRIES = DEFAULT_RETRIES


@dataclass(frozen=True)
class ProxySource:
    name: str
    url: str
    protocol: Optional[str] = None  # "http", "socks4", "socks5", or None for mixed/prefixed
    description: str = ""


# Curated public proxy repositories and APIs providing free, frequently updated proxy lists
DEFAULT_SOURCES: list[ProxySource] = [
    # Proxifly (multi-protocol raw lists)
    ProxySource(
        name="proxifly-all",
        url="https://raw.githubusercontent.com/proxifly/free-proxy-list/main/proxies/all/data.txt",
        protocol=None,
        description="Proxifly All Protocols (prefixed)",
    ),
    ProxySource(
        name="proxifly-us",
        url="https://raw.githubusercontent.com/proxifly/free-proxy-list/refs/heads/main/proxies/countries/US/data.txt",
        protocol=None,
        description="Proxifly US Proxies",
    ),
    # TheSpeedX / PROXY-List (one of the largest and most reliable community lists)
    ProxySource(
        name="thespeedx-http",
        url="https://raw.githubusercontent.com/TheSpeedX/PROXY-List/master/http.txt",
        protocol="http",
        description="TheSpeedX HTTP",
    ),
    ProxySource(
        name="thespeedx-socks4",
        url="https://raw.githubusercontent.com/TheSpeedX/PROXY-List/master/socks4.txt",
        protocol="socks4",
        description="TheSpeedX SOCKS4",
    ),
    ProxySource(
        name="thespeedx-socks5",
        url="https://raw.githubusercontent.com/TheSpeedX/PROXY-List/master/socks5.txt",
        protocol="socks5",
        description="TheSpeedX SOCKS5",
    ),
    # monosans / proxy-list (updated every 30 minutes)
    ProxySource(
        name="monosans-http",
        url="https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/http.txt",
        protocol="http",
        description="monosans HTTP",
    ),
    ProxySource(
        name="monosans-socks4",
        url="https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/socks4.txt",
        protocol="socks4",
        description="monosans SOCKS4",
    ),
    ProxySource(
        name="monosans-socks5",
        url="https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/socks5.txt",
        protocol="socks5",
        description="monosans SOCKS5",
    ),
    # hookzof / socks5_list (dedicated SOCKS5 repository)
    ProxySource(
        name="hookzof-socks5",
        url="https://raw.githubusercontent.com/hookzof/socks5_list/master/proxy.txt",
        protocol="socks5",
        description="hookzof SOCKS5",
    ),
    # sunny9577 / proxy-scraper
    ProxySource(
        name="sunny9577-http",
        url="https://raw.githubusercontent.com/sunny9577/proxy-scraper/master/generated/http_proxies.txt",
        protocol="http",
        description="sunny9577 HTTP",
    ),
    ProxySource(
        name="sunny9577-socks4",
        url="https://raw.githubusercontent.com/sunny9577/proxy-scraper/master/generated/socks4_proxies.txt",
        protocol="socks4",
        description="sunny9577 SOCKS4",
    ),
    ProxySource(
        name="sunny9577-socks5",
        url="https://raw.githubusercontent.com/sunny9577/proxy-scraper/master/generated/socks5_proxies.txt",
        protocol="socks5",
        description="sunny9577 SOCKS5",
    ),
    # jetkai / proxy-list
    ProxySource(
        name="jetkai-http",
        url="https://raw.githubusercontent.com/jetkai/proxy-list/main/online-proxies/txt/proxies-http.txt",
        protocol="http",
        description="jetkai HTTP",
    ),
    ProxySource(
        name="jetkai-socks4",
        url="https://raw.githubusercontent.com/jetkai/proxy-list/main/online-proxies/txt/proxies-socks4.txt",
        protocol="socks4",
        description="jetkai SOCKS4",
    ),
    ProxySource(
        name="jetkai-socks5",
        url="https://raw.githubusercontent.com/jetkai/proxy-list/main/online-proxies/txt/proxies-socks5.txt",
        protocol="socks5",
        description="jetkai SOCKS5",
    ),
    # roosterkid / openproxylist
    ProxySource(
        name="roosterkid-https",
        url="https://raw.githubusercontent.com/roosterkid/openproxylist/main/HTTPS_RAW.txt",
        protocol="http",
        description="roosterkid HTTPS",
    ),
    ProxySource(
        name="roosterkid-socks4",
        url="https://raw.githubusercontent.com/roosterkid/openproxylist/main/SOCKS4_RAW.txt",
        protocol="socks4",
        description="roosterkid SOCKS4",
    ),
    ProxySource(
        name="roosterkid-socks5",
        url="https://raw.githubusercontent.com/roosterkid/openproxylist/main/SOCKS5_RAW.txt",
        protocol="socks5",
        description="roosterkid SOCKS5",
    ),
    # ProxyScrape public API
    ProxySource(
        name="proxyscrape-http",
        url="https://api.proxyscrape.com/v2/?request=displayproxies&protocol=http&timeout=10000&country=all&ssl=all&anonymity=all",
        protocol="http",
        description="ProxyScrape HTTP API",
    ),
    ProxySource(
        name="proxyscrape-socks4",
        url="https://api.proxyscrape.com/v2/?request=displayproxies&protocol=socks4&timeout=10000&country=all",
        protocol="socks4",
        description="ProxyScrape SOCKS4 API",
    ),
    ProxySource(
        name="proxyscrape-socks5",
        url="https://api.proxyscrape.com/v2/?request=displayproxies&protocol=socks5&timeout=10000&country=all",
        protocol="socks5",
        description="ProxyScrape SOCKS5 API",
    ),
]

# Regex to parse proxy lines in various formats:
# - scheme://[auth@]host:port
# - [auth@]host:port
# - host:port:extra_info (like :Country)
PROXY_LINE_PATTERN = re.compile(
    r"^(?:(?P<proto>https?|socks[45])://)?"
    r"(?:(?P<auth>[a-zA-Z0-9_.-]+:[^@]+)@)?"
    r"(?P<host>[0-9a-zA-Z.-]+):(?P<port>\d+)"
)


def parse_proxy_line(line: str, default_protocol: Optional[str] = "http") -> Optional[str]:
    """
    Parse a single proxy line and normalize it to `protocol://[auth@]host:port`.
    Returns None if line is invalid or not a proxy.
    """
    line = line.strip()
    if not line or line.startswith(("#", "//", ";")):
        return None

    match = PROXY_LINE_PATTERN.match(line)
    if not match:
        return None

    port = int(match.group("port"))
    if not (1 <= port <= 65535):
        return None

    proto = match.group("proto") or default_protocol or "http"
    proto = proto.lower()
    if proto not in ("http", "https", "socks4", "socks5"):
        return None

    auth = f"{match.group('auth')}@" if match.group("auth") else ""
    host = match.group("host")

    return f"{proto}://{auth}{host}:{port}"


async def fetch_single_source(
    session: aiohttp.ClientSession,
    source: ProxySource,
    timeout_sec: float = 20.0,
) -> list[str]:
    """Fetch proxies from one source and parse them."""
    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    try:
        async with session.get(source.url, timeout=timeout) as response:
            if response.status != 200:
                print(f"[!] Source {source.name} returned HTTP {response.status}")
                return []

            text = await response.text(errors="ignore")

        proxies = []
        for line in text.splitlines():
            parsed = parse_proxy_line(line, default_protocol=source.protocol)
            if parsed:
                proxies.append(parsed)

        return proxies

    except Exception as exc:
        err_msg = str(exc) or type(exc).__name__
        print(f"[!] Error fetching {source.name}: {err_msg}")
        return []


async def download_proxy_list(
    sources: Optional[Sequence[ProxySource]] = None,
    allowed_protocols: Optional[set[str]] = None,
) -> list[str]:
    """
    Download and parse proxy lists in parallel across multiple sources.
    Deduplicates results while preserving protocol formatting.
    """
    if sources is None:
        sources = DEFAULT_SOURCES

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }

    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
        fetch_tasks = [
            fetch_single_source(session, source)
            for source in sources
        ]
        results = await asyncio.gather(*fetch_tasks, return_exceptions=False)

    all_proxies = [proxy for sublist in results for proxy in sublist]

    # Filter by allowed protocols if specified
    if allowed_protocols:
        all_proxies = [
            p for p in all_proxies
            if p.split("://", 1)[0].lower() in allowed_protocols
        ]

    # Deduplicate while preserving order
    unique_proxies = list(dict.fromkeys(all_proxies))
    return unique_proxies


async def check_http_proxy(
    proxy: str,
    session: aiohttp.ClientSession,
    test_url: str = DEFAULT_TEST_URL,
    timeout_sec: float = DEFAULT_TIMEOUT,
) -> bool:
    """Check whether an HTTP/HTTPS proxy is functional."""
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_sec)
        async with session.get(
            test_url,
            proxy=proxy,
            timeout=timeout,
        ) as response:
            if response.status != 200:
                return False
            await response.read()
            return True

    except (
        aiohttp.ClientError,
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
    ):
        return False
    except Exception:
        return False


async def check_socks_proxy(
    proxy: str,
    test_url: str = DEFAULT_TEST_URL,
    timeout_sec: float = DEFAULT_TIMEOUT,
) -> bool:
    """Check whether a SOCKS4/SOCKS5 proxy is functional."""
    connector = None
    try:
        connector = ProxyConnector.from_url(proxy)
        timeout = aiohttp.ClientTimeout(total=timeout_sec)

        async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
        ) as session:
            async with session.get(test_url) as response:
                if response.status != 200:
                    return False
                await response.read()
                return True

    except (
        ProxyError,
        ProxyConnectionError,
        ProxyTimeoutError,
        aiohttp.ClientError,
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
    ):
        return False
    except Exception:
        return False
    finally:
        if connector is not None:
            await connector.close()


async def check_proxy(
    proxy: str,
    http_session: Optional[aiohttp.ClientSession] = None,
    test_url: str = DEFAULT_TEST_URL,
    timeout_sec: float = DEFAULT_TIMEOUT,
) -> bool:
    """
    Check any proxy (HTTP, HTTPS, SOCKS4, SOCKS5).
    Safely catches any unexpected errors without crashing.
    """
    scheme = proxy.split("://", 1)[0].lower()

    try:
        if scheme in ("http", "https"):
            if http_session is not None:
                return await asyncio.wait_for(
                    check_http_proxy(proxy, http_session, test_url=test_url, timeout_sec=timeout_sec),
                    timeout=timeout_sec,
                )
            else:
                timeout = aiohttp.ClientTimeout(total=timeout_sec)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    return await check_http_proxy(
                        proxy, session, test_url=test_url, timeout_sec=timeout_sec
                    )

        elif scheme in ("socks4", "socks5"):
            return await asyncio.wait_for(
                check_socks_proxy(proxy, test_url=test_url, timeout_sec=timeout_sec),
                timeout=timeout_sec,
            )

        return False

    except (
        ProxyError,
        ProxyConnectionError,
        ProxyTimeoutError,
        aiohttp.ClientError,
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
    ):
        return False
    except Exception as exc:
        print(f"Error checking {proxy}: {exc}")
        return False


def save_valid_proxies(proxies: Sequence[str], output_file: str) -> None:
    """Save unique sorted proxies to file."""
    unique = sorted(
        set(proxies),
        key=lambda p: (p.split("://", 1)[0], p),
    )
    output_path = Path(output_file)
    content = "\n".join(unique) + ("\n" if unique else "")
    output_path.write_text(content, encoding="utf-8")


def load_existing_proxies(output_file: str) -> list[str]:
    """Load existing proxies from output file if it exists."""
    output_path = Path(output_file)
    if not output_path.exists():
        return []

    proxies = []
    for line in output_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            proxies.append(line)
    return proxies


async def run_checker(
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout_sec: float = DEFAULT_TIMEOUT,
    output_file: str = DEFAULT_OUTPUT_FILE,
    test_url: str = DEFAULT_TEST_URL,
    protocols: Optional[Sequence[str]] = None,
    max_proxies: Optional[int] = None,
    shuffle: bool = True,
    sources: Optional[Sequence[ProxySource]] = None,
    keep_existing: bool = False,
    write_interval: int = DEFAULT_WRITE_INTERVAL,
) -> list[str]:
    """
    Main asynchronous proxy checking runner.
    """
    allowed_protocols = set(p.lower() for p in protocols) if protocols else None

    print("=" * 60)
    print("Multi-Source Proxy Checker")
    print("=" * 60)
    print(f"Sources to fetch:    {len(sources or DEFAULT_SOURCES)} source(s)")
    print(f"Concurrency:         {concurrency}")
    print(f"Timeout:             {timeout_sec}s")
    print(f"Test URL:            {test_url}")
    print(f"Protocols:           {', '.join(allowed_protocols) if allowed_protocols else 'all'}")
    print(f"Output File:         {output_file}")
    print("=" * 60)

    print("\nDownloading proxy lists from sources in parallel...")
    proxies = await download_proxy_list(
        sources=sources,
        allowed_protocols=allowed_protocols,
    )

    if keep_existing:
        existing = load_existing_proxies(output_file)
        if allowed_protocols:
            existing = [e for e in existing if e.split("://", 1)[0].lower() in allowed_protocols]
        print(f"Loaded {len(existing):,} existing proxies from {output_file}.")
        proxies.extend(existing)
        proxies = list(dict.fromkeys(proxies))

    if shuffle:
        random.shuffle(proxies)

    if max_proxies and len(proxies) > max_proxies:
        print(f"Limiting proxy pool to {max_proxies:,} (from {len(proxies):,}).")
        proxies = proxies[:max_proxies]

    total_proxies = len(proxies)
    print(f"Total unique proxies queued for check: {total_proxies:,}\n")

    if not total_proxies:
        print("No proxies found to check.")
        return []

    # Queue and worker setup
    queue: asyncio.Queue[str] = asyncio.Queue()
    for proxy in proxies:
        queue.put_nowait(proxy)

    valid_proxies: list[str] = []
    completed = 0
    valid_count = 0
    invalid_count = 0
    lock = asyncio.Lock()
    start_time = time.time()
    last_saved_count = 0

    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    connector = aiohttp.TCPConnector(
        limit=concurrency,
        ssl=False,
    )

    async with aiohttp.ClientSession(
        timeout=timeout,
        connector=connector,
    ) as http_session:

        async def worker():
            nonlocal completed, valid_count, invalid_count, last_saved_count

            while True:
                try:
                    proxy = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

                try:
                    is_valid = await check_proxy(
                        proxy,
                        http_session=http_session,
                        test_url=test_url,
                        timeout_sec=timeout_sec,
                    )
                except Exception:
                    is_valid = False

                async with lock:
                    completed += 1
                    if is_valid:
                        valid_count += 1
                        valid_proxies.append(proxy)
                        status_str = f"VALID   {proxy}"
                    else:
                        invalid_count += 1
                        status_str = f"INVALID {proxy}"

                    elapsed = time.time() - start_time
                    speed = completed / elapsed if elapsed > 0 else 0
                    print(
                        f"[{completed:,}/{total_proxies:,}] "
                        f"(valid: {valid_count:,}) "
                        f"{status_str} "
                        f"({speed:.1f} prx/s)"
                    )

                    # Periodically save valid proxies to avoid data loss
                    if write_interval > 0 and (valid_count - last_saved_count) >= write_interval:
                        save_valid_proxies(valid_proxies, output_file)
                        last_saved_count = valid_count

                queue.task_done()

        worker_count = min(concurrency, total_proxies)
        workers = [asyncio.create_task(worker()) for _ in range(worker_count)]

        try:
            await asyncio.gather(*workers)
        except asyncio.CancelledError:
            print("\nCheckers cancelled, finalizing results...")

    # Final save
    save_valid_proxies(valid_proxies, output_file)

    elapsed_total = time.time() - start_time
    output_path = Path(output_file).resolve()

    print()
    print("=" * 60)
    print("Proxy Check Finished")
    print("=" * 60)
    print(f"Elapsed Time:    {elapsed_total:.2f} seconds")
    print(f"Total Checked:   {completed:,} / {total_proxies:,}")
    print(f"Valid Proxies:   {valid_count:,} ({valid_count / completed * 100:.1f}%)" if completed else "Valid Proxies: 0")
    print(f"Invalid:         {invalid_count:,}")
    print(f"Saved to:        {output_path}")
    print("=" * 60)

    return valid_proxies


def parse_args():
    parser = argparse.ArgumentParser(
        description="High-Performance Multi-Source Proxy Checker for HTTP/HTTPS/SOCKS4/SOCKS5",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-c",
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="Number of concurrent proxy checking workers.",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="Timeout in seconds for checking each proxy.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_FILE,
        help="Output file path to save valid proxies.",
    )
    parser.add_argument(
        "--test-url",
        type=str,
        default=DEFAULT_TEST_URL,
        help="Target URL used to verify proxy connectivity.",
    )
    parser.add_argument(
        "-p",
        "--protocols",
        nargs="+",
        choices=["http", "https", "socks4", "socks5"],
        default=None,
        help="Filter specific protocols to check (e.g. -p http socks5). Defaults to all.",
    )
    parser.add_argument(
        "-m",
        "--max-proxies",
        type=int,
        default=None,
        help="Maximum number of proxies to test (useful for quick testing).",
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Disable random shuffling of downloaded proxies.",
    )
    parser.add_argument(
        "-k",
        "--keep-existing",
        action="store_true",
        help="Include and re-test proxies from the existing output file.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Filter sources by name or substring (e.g. --sources thespeedx monosans).",
    )
    parser.add_argument(
        "--custom-sources",
        nargs="+",
        default=None,
        help="Additional custom proxy list URLs to download.",
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="List all built-in proxy sources and exit.",
    )
    parser.add_argument(
        "--write-interval",
        type=int,
        default=DEFAULT_WRITE_INTERVAL,
        help="Save valid proxies to disk every N valid ones found.",
    )

    return parser.parse_args()


async def main():
    args = parse_args()

    if args.list_sources:
        print("Available Built-in Proxy Sources:")
        print("-" * 70)
        for idx, src in enumerate(DEFAULT_SOURCES, start=1):
            proto_str = f"[{src.protocol}]" if src.protocol else "[mixed]"
            print(f"{idx:2d}. {src.name:20} {proto_str:8} {src.description} -> {src.url}")
        return

    selected_sources = list(DEFAULT_SOURCES)

    if args.sources:
        source_queries = [s.lower() for s in args.sources]
        selected_sources = [
            src for src in selected_sources
            if any(q in src.name.lower() or q in src.description.lower() for q in source_queries)
        ]
        if not selected_sources:
            print(f"Error: No sources matched queries: {args.sources}")
            return

    if args.custom_sources:
        for idx, custom_url in enumerate(args.custom_sources, start=1):
            selected_sources.append(
                ProxySource(
                    name=f"custom-source-{idx}",
                    url=custom_url,
                    protocol=None,
                    description=f"Custom source: {custom_url}",
                )
            )

    try:
        await run_checker(
            concurrency=args.concurrency,
            timeout_sec=args.timeout,
            output_file=args.output,
            test_url=args.test_url,
            protocols=args.protocols,
            max_proxies=args.max_proxies,
            shuffle=not args.no_shuffle,
            sources=selected_sources,
            keep_existing=args.keep_existing,
            write_interval=args.write_interval,
        )
    except KeyboardInterrupt:
        print("\n[!] Execution interrupted by user. Valid proxies so far were saved.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped by user.")
