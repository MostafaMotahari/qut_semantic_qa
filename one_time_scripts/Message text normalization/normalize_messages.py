import asyncio
import re
import unicodedata

from tortoise import Tortoise

from src.models import Message
from database import TORTOISE_ORM


# ---------------------------------------------------------
# Config
# ---------------------------------------------------------

BATCH_SIZE = 2000


# ---------------------------------------------------------
# Regexes
# ---------------------------------------------------------

# URLs
URL_RE = re.compile(
    r"(?i)\b("
    r"(?:https?://|www\.)"
    r"[^\s<>\"]+"
    r")"
)

# Telegram / social mentions
MENTION_RE = re.compile(
    r"(?<!\w)@[A-Za-z0-9_]{2,64}"
)

# Multiple whitespace characters
WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------
# Character normalization
# ---------------------------------------------------------

ARABIC_TO_PERSIAN = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
})


def remove_invisible_characters(text: str) -> str:
    """
    Remove Unicode control / formatting characters that are
    generally noise, while preserving characters important
    for Persian and emoji sequences.

    Preserved:
        ZWNJ = \\u200c
        ZWJ  = \\u200d
    """

    result = []

    for char in text:
        codepoint = ord(char)

        # Preserve Persian ZWNJ
        if codepoint == 0x200C:
            result.append(char)
            continue

        # Preserve emoji ZWJ
        if codepoint == 0x200D:
            result.append(char)
            continue

        category = unicodedata.category(char)

        # Control characters
        if category == "Cc":
            continue

        # Format characters.
        # We remove them except ZWNJ/ZWJ above.
        if category == "Cf":
            continue

        result.append(char)

    return "".join(result)


# ---------------------------------------------------------
# Main normalization
# ---------------------------------------------------------

def normalize_text(text: str | None) -> str | None:
    if text is None:
        return None

    if not text:
        return ""

    # -----------------------------------------------------
    # 1. Unicode normalization
    # -----------------------------------------------------

    text = unicodedata.normalize("NFKC", text)

    # -----------------------------------------------------
    # 2. Normalize Persian / Arabic characters
    # -----------------------------------------------------

    text = text.translate(ARABIC_TO_PERSIAN)

    # -----------------------------------------------------
    # 3. Remove problematic invisible/control characters
    # -----------------------------------------------------

    text = remove_invisible_characters(text)

    # -----------------------------------------------------
    # 4. Normalize whitespace
    # -----------------------------------------------------

    text = WHITESPACE_RE.sub(" ", text).strip()

    # -----------------------------------------------------
    # 5. Normalize URLs
    # -----------------------------------------------------

    text = URL_RE.sub("<URL>", text)

    # -----------------------------------------------------
    # 6. Normalize mentions
    # -----------------------------------------------------

    text = MENTION_RE.sub("<USER>", text)

    return text


# ---------------------------------------------------------
# Database
# ---------------------------------------------------------

async def init_db():
    await Tortoise.init(TORTOISE_ORM)


async def normalize_all_messages():
    total = 0
    with_text = 0
    normalized = 0
    empty_after_normalization = 0

    batch = []

    async for message in Message.all().only("id", "text"):
        total += 1

        result = normalize_text(message.text)

        message.normalized_text = result
        batch.append(message)

        if message.text:
            with_text += 1

            if result:
                normalized += 1
            else:
                empty_after_normalization += 1

        if len(batch) >= BATCH_SIZE:
            await Message.bulk_update(
                batch,
                fields=["normalized_text"],
                batch_size=BATCH_SIZE,
            )

            print(
                f"processed={total:,} "
                f"with_text={with_text:,} "
                f"normalized={normalized:,} "
                f"empty={empty_after_normalization:,}"
            )

            batch.clear()

    if batch:
        await Message.bulk_update(
            batch,
            fields=["normalized_text"],
            batch_size=BATCH_SIZE,
        )

    print()
    print(f"Total messages: {total:,}")
    print(f"Messages with text: {with_text:,}")
    print(f"Normalized messages: {normalized:,}")
    print(f"Empty after normalization: {empty_after_normalization:,}")


async def main():
    await init_db()

    try:
        await normalize_all_messages()
    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
