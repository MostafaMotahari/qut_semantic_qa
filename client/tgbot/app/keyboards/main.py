"""
Inline and reply keyboards.
"""

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, KeyboardButton


def main_menu() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="🔍 پرسیدن سؤال")],
            [KeyboardButton(text="🆕 گفتگوی جدید")],
            [KeyboardButton(text="ℹ️ راهنما")],
        ],
        resize_keyboard=True,
        input_field_placeholder="سؤالت دربارهٔ صنعتی قم چیه؟",
    )


def cancel() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="فعلاً بی‌خیال", callback_data="cancel")]
        ]
    )


ENTITY_TYPE_FA: dict[str, str] = {
    "professor": "استاد",
    "course": "درس",
    "department": "دانشکده/گروه",
    "staff": "کارمند",
    "person": "شخص",
    "office": "اداره/دفتر",
    "system": "سامانه",
    "location": "مکان",
    "organization": "نهاد",
    "event": "رویداد",
    "policy": "قانون",
}


def clarification_keyboard(token: str, group: dict) -> InlineKeyboardMarkup:
    """Build inline disambiguation buttons for an ambiguous entity group."""
    rows: list[list[InlineKeyboardButton]] = []
    candidates = group.get("candidates") or []
    for idx, cand in enumerate(candidates[:6]):
        name = str(cand.get("canonical_name") or "گزینه")
        etype = ENTITY_TYPE_FA.get(str(cand.get("entity_type") or "").lower(), "")
        label = f"{name} ({etype})" if etype else name
        rows.append([InlineKeyboardButton(text=label[:60], callback_data=f"cl:{token}:{idx}")])

    rows.append([
        InlineKeyboardButton(text="همه رو بررسی کن", callback_data=f"cl:{token}:all"),
        InlineKeyboardButton(text="توقف جست‌وجو", callback_data=f"cl:{token}:cancel"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)
