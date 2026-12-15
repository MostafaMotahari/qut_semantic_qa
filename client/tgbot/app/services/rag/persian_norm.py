"""
Persian & academic text normalization, digit canonicalization, and fuzzy matching helpers.

Designed to stay dependency-free in pure stdlib while accelerating automatically with
`rapidfuzz` when installed.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
import unicodedata

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:  # pragma: no cover - optional C-extension acceleration
    _rf_fuzz = None


ARABIC_TO_PERSIAN = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
})

DIGIT_TO_ASCII = str.maketrans({
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
})

NUMBER_WORD_MAP: dict[str, str] = {
    "یک": "1",
    "اول": "1",
    "دو": "2",
    "دوم": "2",
    "سه": "3",
    "سوم": "3",
    "چهار": "4",
    "چهارم": "4",
    "پنج": "5",
    "پنجم": "5",
    "شش": "6",
    "ششم": "6",
}

ACADEMIC_PREFIXES: frozenset[str] = frozenset({
    "دکتر",
    "استاد",
    "مهندس",
    "آقای",
    "آقا",
    "خانم",
    "خانوم",
    "جناب",
    "درس",
    "دروس",
    "آزمایشگاه",
    "آز",
    "کارگاه",
    "دانشکده",
    "گروه",
    "سامانه",
    "سایت",
})

QUERY_STOPWORDS: frozenset[str] = frozenset({
    "در", "به", "از", "با", "برای", "را", "رو", "که", "این", "اون", "آن",
    "هم", "یا", "و", "تا", "بر", "روی", "تو", "توی", "بین", "درباره", "راجع",
    "مورد", "چطور", "چطوره", "چطوری", "چگونه", "چیه", "چیست", "کی", "کیه",
    "کیا", "کی‌ها", "کدوم", "کدام", "کجاست", "کجا", "چند", "چقدر", "آیا",
    "ایا", "میشه", "میشود", "می‌شه", "می‌شود", "بشه", "بشود", "هست", "است",
    "بود", "شد", "داره", "دارد", "نداره", "ندارد", "خوب", "خوبه", "بد", "بده",
    "بهتر", "بهتره", "سخت", "سخته", "راحت", "راحته", "آسون", "آسونه",
    "بردارم", "بگیرم", "بگذرونم", "بچه‌ها", "بچه ها", "دانشجو", "دانشجویان",
    "نظر", "نظرات", "تجربه", "لطفا", "لطفاً", "سلام", "ممنون", "مرسی",
})

WHITESPACE_RE = re.compile(r"\s+")
PUNCT_STRIP_RE = re.compile(r"[^\w\s\u200c]", re.UNICODE)
SLUG_SEPARATOR_RE = re.compile(r"[\s\-/]+")
MULTI_UNDERSCORE_RE = re.compile(r"_+")


def remove_invisible_characters(text: str) -> str:
    """Remove invisible format/control characters while preserving ZWNJ and emoji ZWJ."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp in (0x200C, 0x200D):
            out.append(ch)
            continue
        if unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        out.append(ch)
    return "".join(out)


def normalize_persian_text(text: str | None) -> str:
    """Normalize NFKC, Arabic/Persian letters, invisible chars, and whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(ARABIC_TO_PERSIAN)
    cleaned = remove_invisible_characters(cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_digits_and_numbers(text: str) -> str:
    """Normalize Persian/Arabic digits to ASCII and standalone academic number words."""
    converted = normalize_persian_text(text).translate(DIGIT_TO_ASCII)
    converted = converted.replace("\u200c", " ")
    tokens = WHITESPACE_RE.sub(" ", converted).strip().split(" ")
    mapped = [NUMBER_WORD_MAP.get(tok, tok) for tok in tokens if tok]
    return " ".join(mapped)


def normalize_lookup_key(text: str | None) -> str:
    """Canonical casefolded lookup key preserving Persian words while normalizing ZWNJ/digits."""
    if not text:
        return ""
    base = normalize_digits_and_numbers(text)
    base = PUNCT_STRIP_RE.sub(" ", base)
    return WHITESPACE_RE.sub(" ", base).strip().casefold()


def strip_academic_prefixes(text: str | None) -> str:
    """Strip common academic titles/prefixes (e.g. دکتر، استاد، درس) for stem matching."""
    key = normalize_lookup_key(text)
    if not key:
        return ""
    tokens = [tok for tok in key.split(" ") if tok and tok not in ACADEMIC_PREFIXES]
    return " ".join(tokens) if tokens else key


def normalize_topic_slug(name: str) -> str:
    """Normalize a topic identifier toward lowercase ASCII `snake_case`."""
    cleaned = unicodedata.normalize("NFKC", name).strip().lower()
    cleaned = SLUG_SEPARATOR_RE.sub("_", cleaned)
    ascii_only = re.sub(r"[^a-z0-9_]", "", cleaned)
    candidate = ascii_only if any("a" <= ch <= "z" for ch in ascii_only) else cleaned
    candidate = MULTI_UNDERSCORE_RE.sub("_", candidate).strip("_")
    return candidate[:512]


def significant_tokens(text: str | None, *, min_len: int = 2) -> list[str]:
    """Return informative tokens after academic normalization and stopword filtering."""
    stemmed = strip_academic_prefixes(text)
    if not stemmed:
        return []
    return [
        tok
        for tok in stemmed.split(" ")
        if (len(tok) >= min_len or tok.isdigit()) and tok not in QUERY_STOPWORDS
    ]


def extract_query_ngrams(text: str, min_n: int = 1, max_n: int = 4) -> list[str]:
    """Build normalized sliding word n-grams (both full and stopword-trimmed forms)."""
    key = normalize_lookup_key(text)
    if not key:
        return []
    tokens = [t for t in key.split(" ") if t]
    seen: set[str] = set()
    spans: list[str] = []

    for n in range(min_n, max_n + 1):
        if n > len(tokens):
            break
        for i in range(0, len(tokens) - n + 1):
            window = tokens[i : i + n]
            if all(w in QUERY_STOPWORDS or w in ACADEMIC_PREFIXES for w in window):
                continue
            span = " ".join(window)
            if len(span) >= 2 and span not in seen:
                seen.add(span)
                spans.append(span)
            stripped = strip_academic_prefixes(span)
            if len(stripped) >= 2 and stripped not in seen:
                seen.add(stripped)
                spans.append(stripped)
    return spans


def fuzzy_ratio(a: str, b: str, *, normalized: bool = False) -> float:
    """
    Compute fuzzy similarity in [0.0, 100.0] using RapidFuzz WRatio when available,
    falling back to pure-Python SequenceMatcher + token overlap.
    """
    if not a or not b:
        return 0.0
    if a == b:
        return 100.0
    if not normalized:
        na = normalize_lookup_key(a)
        nb = normalize_lookup_key(b)
        if na and nb:
            if na == nb:
                return 100.0
            a, b = na, nb
    if _rf_fuzz is not None:
        return float(_rf_fuzz.WRatio(a, b))

    seq_score = SequenceMatcher(None, a, b).ratio() * 100.0
    toks_a = set(a.split())
    toks_b = set(b.split())
    if not toks_a or not toks_b:
        return seq_score
    inter = len(toks_a & toks_b)
    if toks_a <= toks_b or toks_b <= toks_a:
        subset_score = 90.0 * (inter / max(len(toks_a), len(toks_b))) + 10.0
        return max(seq_score, subset_score)
    jaccard = (2.0 * inter / (len(toks_a) + len(toks_b))) * 100.0
    return max(seq_score, jaccard)
