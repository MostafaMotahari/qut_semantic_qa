"""
Gregorian-to-Jalali (Solar Hijri) date formatting helpers for display & RAG context.

Database columns remain untouched in Gregorian/UTC; conversion happens strictly
at presentation/context boundaries.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import re
from typing import Any

TEHRAN_TZ = timezone(timedelta(hours=3, minutes=30))

JALALI_MONTHS_FA: tuple[str, ...] = (
    "فروردین",
    "اردیبهشت",
    "خرداد",
    "تیر",
    "مرداد",
    "شهریور",
    "مهر",
    "آبان",
    "آذر",
    "دی",
    "بهمن",
    "اسفند",
)

_PERSIAN_DIGITS_MAP = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_ASCII_DIGITS_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_YMD_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})")


def to_persian_digits(text: str) -> str:
    """Convert ASCII digits in `text` to Persian digits."""
    return text.translate(_PERSIAN_DIGITS_MAP)


def to_ascii_digits(text: str) -> str:
    """Convert Persian/Arabic digits in `text` to ASCII digits."""
    return text.translate(_ASCII_DIGITS_MAP)


def gregorian_to_jalali(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    """Convert a Gregorian (year, month, day) tuple to Jalali (year, month, day)."""
    g_d_m = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    if gy > 1600:
        jy = 979
        gy -= 1600
    else:
        jy = 0
        gy -= 621

    gy2 = gy + 1 if gm > 2 else gy
    days = (
        365 * gy
        + (gy2 + 3) // 4
        - (gy2 + 99) // 100
        + (gy2 + 399) // 400
        - 80
        + gd
        + g_d_m[gm - 1]
    )
    jy += 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365

    if days < 186:
        jm = 1 + days // 31
        jd = 1 + (days % 31)
    else:
        jm = 7 + (days - 186) // 30
        jd = 1 + ((days - 186) % 30)
    return jy, jm, jd


def _extract_jalali_ymd(val: Any) -> tuple[int, int, int] | None:
    """Parse a datetime, date, or YYYY-MM-DD/YYYY/MM/DD string into Jalali (Y, M, D)."""
    if val is None:
        return None

    if isinstance(val, datetime):
        dt = val.astimezone(TEHRAN_TZ) if val.tzinfo is not None else val
        return gregorian_to_jalali(dt.year, dt.month, dt.day)

    if isinstance(val, date):
        return gregorian_to_jalali(val.year, val.month, val.day)

    raw = to_ascii_digits(str(val).strip())
    if not raw or raw == "-":
        return None

    # ISO timestamp with timezone (e.g. 2026-03-20T21:30:00Z)
    if "T" in raw or (len(raw) > 10 and ("+" in raw[10:] or raw.endswith("Z"))):
        try:
            iso_str = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is not None:
                dt = dt.astimezone(TEHRAN_TZ)
            return gregorian_to_jalali(dt.year, dt.month, dt.day)
        except ValueError:
            pass

    m = _YMD_RE.match(raw)
    if not m:
        return None

    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return None

    # Idempotent if already a Jalali year (< 1600, e.g. 1398..1410)
    if y < 1600:
        return y, mo, d
    return gregorian_to_jalali(y, mo, d)


def format_jalali_date(val: Any, *, persian_digits: bool = False) -> str:
    """
    Format a Gregorian date/datetime/ISO string as Jalali `YYYY/MM/DD`.
    Returns `"-"` if `val` is None/empty, or preserves unparseable strings.
    """
    if val is None:
        return "-"
    ymd = _extract_jalali_ymd(val)
    if ymd is None:
        s = str(val).strip()
        return s[:10] if s else "-"
    out = f"{ymd[0]:04d}/{ymd[1]:02d}/{ymd[2]:02d}"
    return to_persian_digits(out) if persian_digits else out


def format_jalali_pretty(val: Any, *, persian_digits: bool = True) -> str:
    """Format a date as human-readable Persian Jalali, e.g. `۲۱ بهمن ۱۴۰۴`."""
    ymd = _extract_jalali_ymd(val)
    if ymd is None:
        return "-"
    jy, jm, jd = ymd
    month_name = JALALI_MONTHS_FA[jm - 1]
    out = f"{jd} {month_name} {jy}"
    return to_persian_digits(out) if persian_digits else out
