"""
Persian & university-domain normalization, person-honorific parsing, type compatibility,
and fuzzy similarity utilities for safe `ConversationEntity` deduplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:  # pragma: no cover
    _rf_fuzz = None

ARABIC_TO_PERSIAN = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ة": "ه",
    "أ": "ا",
    "إ": "ا",
    "ؤ": "و",
    "ئ": "ی",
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

WHITESPACE_RE = re.compile(r"\s+")
PUNCT_STRIP_RE = re.compile(r"[^\w\s\u200c]", re.UNICODE)

# Leading honorifics attached to person names (professors, staff, instructors)
FEMALE_TITLES: frozenset[str] = frozenset({"خانم", "خانوم", "سرکار"})
MALE_TITLES: frozenset[str] = frozenset({"آقای", "آقا", "جناب"})
NEUTRAL_PERSON_TITLES: frozenset[str] = frozenset({"دکتر", "استاد", "مهندس", "پروفسور", "حجت", "الاسلام"})
ALL_PERSON_TITLES: frozenset[str] = FEMALE_TITLES | MALE_TITLES | NEUTRAL_PERSON_TITLES

# Course generic prefix words (never include آزمایشگاه / کارگاه / حل / پروژه!)
COURSE_PREFIXES: frozenset[str] = frozenset({"درس", "کلاس", "واحد"})

# Prefixes that define a distinct real-world entity type/concept if present on one side only
DISTINCT_FACILITY_PREFIXES: frozenset[str] = frozenset({
    "آزمایشگاه",
    "آز",
    "کارگاه",
    "سایت",
    "دانشکده",
    "گروه",
    "ساختمان",
    "تالار",
    "سالن",
    "انجمن",
    "کانون",
    "بوفه",
    "سلف",
    "خوابگاه",
    "کتابخانه",
    "سامانه",
    "سایت",
})

PERSON_TYPES: frozenset[str | None] = frozenset({"professor", "person", "staff", "other", None})
STRICT_PERSON_TYPES: frozenset[str] = frozenset({"professor", "person", "staff"})
COURSE_TYPES: frozenset[str | None] = frozenset({"course", "other", None})

ENTITY_TYPE_PRIORITY: dict[str, int] = {
    "professor": 6,
    "course": 6,
    "department": 5,
    "system": 5,
    "location": 5,
    "office": 5,
    "organization": 5,
    "event": 5,
    "policy": 5,
    "staff": 4,
    "person": 3,
    "other": 1,
}


def remove_invisible_characters(text: str) -> str:
    """Remove format/control characters while preserving ZWNJ cleanly."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp == 0x200C:
            out.append(ch)
            continue
        if unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        out.append(ch)
    return "".join(out)


def normalize_persian_text(text: str | None) -> str:
    """Normalize NFKC, Arabic/Persian letters, control characters, and whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(ARABIC_TO_PERSIAN)
    cleaned = remove_invisible_characters(cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_digits_and_numbers(text: str) -> str:
    """Normalize Persian/Arabic digits to ASCII and map standalone Persian ordinal words."""
    converted = normalize_persian_text(text).translate(DIGIT_TO_ASCII).replace("\u200c", " ")
    tokens = WHITESPACE_RE.sub(" ", converted).strip().split(" ")
    mapped = [NUMBER_WORD_MAP.get(tok, tok) for tok in tokens if tok]
    return " ".join(mapped)


def normalize_lookup_key(text: str | None) -> str:
    """Canonical lowercase key normalizing Arabic/Persian chars, digits, ZWNJ, and punctuation."""
    if not text:
        return ""
    base = normalize_digits_and_numbers(text)
    base = PUNCT_STRIP_RE.sub(" ", base)
    return WHITESPACE_RE.sub(" ", base).strip().casefold()


def normalize_entity_type(entity_type: str | None) -> str | None:
    if entity_type is None:
        return None
    cleaned = entity_type.strip().lower()
    return cleaned or None


def entity_type_priority(entity_type: str | None) -> int:
    nt = normalize_entity_type(entity_type)
    if nt is None:
        return 0
    return ENTITY_TYPE_PRIORITY.get(nt, 2)


def types_compatible(type_a: str | None, type_b: str | None) -> bool:
    """
    Determine whether two `entity_type` values can belong to the same real-world entity.
    Strict distinct types (e.g. `course` vs `professor`, `location` vs `course`) return False.
    """
    ta = normalize_entity_type(type_a)
    tb = normalize_entity_type(type_b)
    if ta == tb:
        return True
    if ta in ("other", None) or tb in ("other", None):
        return True
    if ta in STRICT_PERSON_TYPES and tb in STRICT_PERSON_TYPES:
        return True
    return False


@dataclass(frozen=True, slots=True)
class PersonSignature:
    titles: tuple[str, ...]
    gender: str  # "male" | "female" | "neutral"
    core_tokens: tuple[str, ...]
    core_str: str
    last_token: str

    @property
    def has_title(self) -> bool:
        return bool(self.titles)

    @property
    def is_single_surname(self) -> bool:
        return len(self.core_tokens) == 1 and not self.core_tokens[0].isdigit()


def parse_person_name(name: str) -> PersonSignature:
    """
    Parse leading academic/polite titles (`دکتر`, `استاد`, `خانم`, `آقای`, `مهندس`)
    while preserving gender cues (`male` vs `female`) and remaining person tokens.
    """
    norm = normalize_lookup_key(name)
    tokens = [t for t in norm.split(" ") if t]
    titles: list[str] = []
    gender = "neutral"

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ALL_PERSON_TITLES:
            titles.append(tok)
            if tok in FEMALE_TITLES and gender != "male":
                gender = "female"
            elif tok in MALE_TITLES and gender != "female":
                gender = "male"
            idx += 1
            continue
        break

    core = tuple(tokens[idx:]) if idx < len(tokens) else tuple(tokens)
    core_str = " ".join(core)
    last_token = core[-1] if core else ""
    return PersonSignature(
        titles=tuple(titles),
        gender=gender,
        core_tokens=core,
        core_str=core_str,
        last_token=last_token,
    )


def strip_course_prefixes(name: str) -> str:
    """Strip ONLY generic leading course words (`درس`, `کلاس`), preserving `آزمایشگاه` / `کارگاه`."""
    norm = normalize_lookup_key(name)
    tokens = [t for t in norm.split(" ") if t]
    while len(tokens) > 1 and tokens[0] in COURSE_PREFIXES:
        tokens.pop(0)
    return " ".join(tokens)


def extract_numbers(text: str) -> tuple[str, ...]:
    norm = normalize_lookup_key(text)
    return tuple(re.findall(r"\d+", norm))


def extract_facility_prefix(text: str) -> str | None:
    norm = normalize_lookup_key(text)
    toks = norm.split(" ")
    if toks and toks[0] in DISTINCT_FACILITY_PREFIXES:
        return toks[0]
    return None


def safe_type_aware_stem(name: str, entity_type: str | None) -> str:
    """Compute canonical comparison stem respecting `entity_type` boundaries."""
    nt = normalize_entity_type(entity_type)
    if nt in STRICT_PERSON_TYPES:
        return parse_person_name(name).core_str
    if nt == "course":
        return strip_course_prefixes(name)
    if nt in ("other", None):
        psig = parse_person_name(name)
        if psig.has_title and psig.core_str:
            return psig.core_str
        return strip_course_prefixes(name)
    return normalize_lookup_key(name)


def fuzzy_similarity(a: str, b: str, *, normalized: bool = True) -> float:
    """Compute similarity in [0.0, 100.0] using RapidFuzz when installed, else SequenceMatcher."""
    if not a or not b:
        return 0.0
    if not normalized:
        a = normalize_lookup_key(a)
        b = normalize_lookup_key(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 100.0
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(a, b))
    sm = SequenceMatcher(None, a, b)
    if sm.real_quick_ratio() < 0.72:
        return sm.real_quick_ratio() * 100.0
    return sm.ratio() * 100.0


def char_trigrams(text: str) -> frozenset[str]:
    cleaned = text.strip()
    if len(cleaned) < 3:
        return frozenset({cleaned}) if cleaned else frozenset()
    return frozenset(cleaned[i : i + 3] for i in range(len(cleaned) - 2))
