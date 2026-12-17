"""
Telegram TG-13 Rich Message (`sendRichMessage` / `InputRichMessage`) renderer.

Converts LLM Markdown responses + Claim-Graph execution results (discovery scorecards,
verbatim student quotes with Jalali dates, coverage warnings, and interactive
in-message buttons) into Telegram Rich HTML with `is_rtl=True`.
"""

from __future__ import annotations

import html
import re
from typing import Any

from aiogram.types import InputRichMessage

from app.services.rag.jalali import format_jalali_date, format_jalali_pretty, to_persian_digits

MAX_RICH_CHARS = 30000
MAX_COPY_TEXT_CHARS = 250

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_HR_RE = re.compile(r"^(?:[-*_]{3,}|═{3,})\s*$")
_UL_RE = re.compile(r"^[-*+]\s+(.+)$")
_OL_RE = re.compile(r"^(\d+)[.)]\s+(.+)$")
_TASK_RE = re.compile(r"^\[( |x|X)\]\s+(.+)$")
_SUMMARY_HEAD_RE = re.compile(
    r"^📌\s*[\*_]{0,2}جمع[\u200c\s]*بندی\s*:?[\*_]{0,2}\s*(.*)$"
)
_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?(?:\s*\|\s*:?-{2,}:?)*\s*\|?$")
_ATTR_LINE_RE = re.compile(r"^[\*_]{0,2}([^:\n]{1,65}):[\*_]{0,2}$")
_GENERIC_ATTR_WORDS = (
    "نقل‌قول",
    "نقل قول",
    "جمع‌بندی",
    "جمع بندی",
    "نکات",
    "مزایا",
    "معایب",
    "هشدار",
    "خلاصه",
    "نتیجه",
)


def _strip_markdown_plain(text: str) -> str:
    """Strip basic markdown markers to produce clean plain text for copy_text/summaries."""
    s = re.sub(r"```[\w+-]*\n?", "", text)
    s = re.sub(r"^#{1,6}\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^>\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"(\*\*|__|~~|==|\|\||`|\*)", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _safe_href(url: str) -> str | None:
    u = url.strip()
    if u.startswith(("https://", "http://", "mailto:", "tel:")):
        return html.escape(u, quote=True)
    return None


def _format_inline(raw: str) -> str:
    """Convert inline Markdown formatting into valid Telegram Rich HTML."""
    placeholders: list[str] = []

    def _stash(rendered: str) -> str:
        idx = len(placeholders)
        placeholders.append(rendered)
        return f"\x00PH{idx}\x00"

    # 1. Inline code spans
    def _repl_code(m: re.Match[str]) -> str:
        return _stash(f"<code>{html.escape(m.group(1), quote=True)}</code>")

    s = re.sub(r"`([^`\n]+?)`", _repl_code, raw)

    # 2. Markdown links [label](url)
    def _repl_link(m: re.Match[str]) -> str:
        label, url = m.group(1), m.group(2)
        safe_u = _safe_href(url)
        if not safe_u:
            return m.group(0)
        return _stash(f'<a href="{safe_u}">{html.escape(label, quote=True)}</a>')

    s = re.sub(r"\[([^\]\n]+)\]\(([^)\s]+)\)", _repl_link, s)

    # 3. Escape remaining HTML characters
    s = html.escape(s, quote=True)

    # 4. Inline emphasis, marks, spoilers
    s = re.sub(r"==([^\n=]+?)==", r"<mark>\1</mark>", s)
    s = re.sub(r"\*\*([^\n*]+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"__([^\n_]+?)__", r"<u>\1</u>", s)
    s = re.sub(r"~~([^\n~]+?)~~", r"<s>\1</s>", s)
    s = re.sub(r"\|\|([^\n|]+?)\|\|", r"<tg-spoiler>\1</tg-spoiler>", s)
    s = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<b>\1</b>", s)

    # 5. Restore placeholders
    for idx, rendered in enumerate(placeholders):
        s = s.replace(f"\x00PH{idx}\x00", rendered)

    return s


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_table_alignments(sep_line: str) -> list[str]:
    cells = _split_table_row(sep_line)
    aligns: list[str] = []
    for cell in cells:
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        elif c.startswith(":"):
            aligns.append("left")
        else:
            aligns.append("")
    return aligns


def _render_table_html(
    headers: list[str],
    rows: list[list[str]],
    *,
    aligns: list[str] | None = None,
    caption: str | None = None,
) -> str:
    ncols = min(20, max([len(headers)] + [len(r) for r in rows] + [1]))
    parts = ['<table bordered striped compact>']
    if caption:
        parts.append(f"<caption>{_format_inline(caption)}</caption>")

    if headers:
        ths = []
        for idx in range(ncols):
            val = headers[idx] if idx < len(headers) else ""
            align = aligns[idx] if aligns and idx < len(aligns) and aligns[idx] else ""
            attr = f' align="{align}"' if align else ""
            ths.append(f"<th{attr}>{_format_inline(val)}</th>")
        parts.append(f"<tr>{''.join(ths)}</tr>")

    for row in rows:
        tds = []
        for idx in range(ncols):
            val = row[idx] if idx < len(row) else ""
            align = aligns[idx] if aligns and idx < len(aligns) and aligns[idx] else ""
            attr = f' align="{align}"' if align else ""
            tds.append(f"<td{attr}>{_format_inline(val)}</td>")
        parts.append(f"<tr>{''.join(tds)}</tr>")

    parts.append("</table>")
    return "".join(parts)


def _extract_attribution(last_block: dict[str, Any] | None) -> str | None:
    """Check if the immediately preceding paragraph is a short quote attribution like `*زهرا:*`."""
    if not last_block or last_block.get("type") != "paragraph":
        return None
    raw_lines = last_block.get("raw_lines") or []
    if len(raw_lines) != 1:
        return None
    line = raw_lines[0].strip()
    m = _ATTR_LINE_RE.match(line)
    if not m:
        return None
    label = _strip_markdown_plain(m.group(1)).strip()
    if not label or any(w in label for w in _GENERIC_ATTR_WORDS):
        return None
    return label


def markdown_to_rich_html(text: str) -> str:
    """
    Convert Markdown-formatted LLM text into valid Telegram Rich HTML
    (headings, tables, lists, expandable blockquotes with `<cite>`, `<mark>`, `<aside>`, `<hr/>`).
    """
    if not text or not text.strip():
        return ""

    # Extract fenced code blocks before line parsing
    code_blocks: list[str] = []

    def _stash_code_block(m: re.Match[str]) -> str:
        lang = (m.group(1) or "").strip()
        code = html.escape(m.group(2).rstrip("\n"), quote=True)
        if lang:
            rendered = f'<pre><code class="language-{html.escape(lang, quote=True)}">{code}</code></pre>'
        else:
            rendered = f"<pre>{code}</pre>"
        idx = len(code_blocks)
        code_blocks.append(rendered)
        return f"\n\x00CODEBLOCK{idx}\x00\n"

    normalized = text.replace("\r\n", "\n")
    normalized = re.sub(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", _stash_code_block, normalized, flags=re.DOTALL)

    lines = normalized.split("\n")
    blocks: list[dict[str, Any]] = []
    i = 0
    pending_aside = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Code block placeholder
        cb_match = re.match(r"^\x00CODEBLOCK(\d+)\x00$", stripped)
        if cb_match:
            pending_aside = False
            blocks.append({"type": "raw", "html": code_blocks[int(cb_match.group(1))]})
            i += 1
            continue

        # Horizontal rule
        if _HR_RE.match(stripped):
            pending_aside = False
            blocks.append({"type": "raw", "html": "<hr/>"})
            i += 1
            continue

        # Summary / Conclusion callout ("📌 جمع‌بندی:")
        sum_match = _SUMMARY_HEAD_RE.match(stripped)
        if sum_match:
            blocks.append({"type": "raw", "html": "<h3>📌 جمع‌بندی</h3>"})
            inline_rest = sum_match.group(1).strip()
            aside_lines: list[str] = [inline_rest] if inline_rest else []
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if not nxt:
                    if aside_lines:
                        break
                    i += 1
                    continue
                if (
                    _HEADING_RE.match(nxt)
                    or _HR_RE.match(nxt)
                    or nxt.startswith(">")
                    or _UL_RE.match(nxt)
                    or _OL_RE.match(nxt)
                ):
                    break
                aside_lines.append(nxt)
                i += 1
            if aside_lines:
                body = "<br>".join(_format_inline(ln) for ln in aside_lines)
                blocks.append({"type": "raw", "html": f"<aside>{body}</aside>"})
                pending_aside = False
            else:
                pending_aside = True
            continue

        # Heading
        h_match = _HEADING_RE.match(stripped)
        if h_match:
            pending_aside = False
            level = len(h_match.group(1))
            tag_lvl = 2 if level <= 2 else (3 if level == 3 else 4)
            blocks.append({"type": "raw", "html": f"<h{tag_lvl}>{_format_inline(h_match.group(2))}</h{tag_lvl}>"})
            i += 1
            continue

        # Markdown table
        if "|" in stripped and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1].strip()):
            pending_aside = False
            headers = _split_table_row(stripped)
            aligns = _parse_table_alignments(lines[i + 1].strip())
            i += 2
            table_rows: list[list[str]] = []
            while i < len(lines):
                rline = lines[i].strip()
                if not rline or "|" not in rline:
                    break
                table_rows.append(_split_table_row(rline))
                i += 1
            blocks.append({"type": "raw", "html": _render_table_html(headers, table_rows, aligns=aligns)})
            continue

        # Blockquote
        if stripped.startswith(">"):
            pending_aside = False
            quote_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                qtext = lines[i].strip()[1:].strip()
                if qtext:
                    quote_lines.append(qtext)
                i += 1
            if quote_lines:
                attrib = _extract_attribution(blocks[-1] if blocks else None)
                if attrib is not None:
                    blocks.pop()
                body = "<br>".join(_format_inline(ql) for ql in quote_lines)
                cite_html = f"<cite>👤 {html.escape(attrib, quote=True)}</cite>" if attrib else ""
                total_len = sum(len(ql) for ql in quote_lines)
                tag = "blockquote expandable" if (len(quote_lines) >= 3 or total_len >= 160) else "blockquote"
                blocks.append({"type": "raw", "html": f"<{tag}>{body}{cite_html}</{tag}>"})
            continue

        # Unordered list
        ul_match = _UL_RE.match(stripped)
        if ul_match:
            pending_aside = False
            items: list[str] = []
            while i < len(lines):
                m = _UL_RE.match(lines[i].strip())
                if not m:
                    break
                item_raw = m.group(1).strip()
                task_m = _TASK_RE.match(item_raw)
                if task_m:
                    checked = " checked" if task_m.group(1).lower() == "x" else ""
                    items.append(f'<li><input type="checkbox"{checked}>{_format_inline(task_m.group(2))}</li>')
                else:
                    items.append(f"<li>{_format_inline(item_raw)}</li>")
                i += 1
            blocks.append({"type": "raw", "html": f"<ul>{''.join(items)}</ul>"})
            continue

        # Ordered list
        ol_match = _OL_RE.match(stripped)
        if ol_match:
            pending_aside = False
            items = []
            while i < len(lines):
                m = _OL_RE.match(lines[i].strip())
                if not m:
                    break
                items.append(f"<li>{_format_inline(m.group(2).strip())}</li>")
                i += 1
            blocks.append({"type": "raw", "html": f"<ol>{''.join(items)}</ol>"})
            continue

        # Paragraph
        para_lines: list[str] = []
        while i < len(lines):
            cur = lines[i].strip()
            if (
                not cur
                or _HEADING_RE.match(cur)
                or _HR_RE.match(cur)
                or _SUMMARY_HEAD_RE.match(cur)
                or cur.startswith(">")
                or _UL_RE.match(cur)
                or _OL_RE.match(cur)
                or re.match(r"^\x00CODEBLOCK\d+\x00$", cur)
                or ("|" in cur and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1].strip()))
            ):
                break
            para_lines.append(cur)
            i += 1

        if para_lines:
            body = "<br>".join(_format_inline(pl) for pl in para_lines)
            if pending_aside:
                blocks.append({"type": "raw", "html": f"<aside>{body}</aside>"})
                pending_aside = False
            else:
                blocks.append({"type": "paragraph", "raw_lines": para_lines, "html": f"<p>{body}</p>"})

    return "\n".join(b["html"] for b in blocks)


def _build_discovery_table_html(step3_execution: dict[str, Any]) -> str:
    """Build a compact striped TG-13 comparison table when discovery candidates exist."""
    tables: list[str] = []
    for sq in step3_execution.get("subquery_results") or []:
        cands = sq.get("discovered_candidates") or []
        if sq.get("mode") != "discovery" or len(cands) < 2:
            continue

        headers = ["گزینه", "آمار نظرات", "مثبت / منفی / مختلط", "آخرین نظر"]
        rows: list[list[str]] = []
        for idx, c in enumerate(cands[:8], 1):
            name = str(c.get("canonical_name") or "نامشخص")
            tot = to_persian_digits(str(int(c.get("total_claims") or 0)))
            pos = to_persian_digits(str(int(c.get("pos_count") or 0)))
            neg = to_persian_digits(str(int(c.get("neg_count") or 0)))
            mix = to_persian_digits(str(int(c.get("mix_count") or 0)))
            jdate = format_jalali_date(c.get("latest_date"), persian_digits=True)
            rows.append([
                f"**{to_persian_digits(str(idx))}. {name}**",
                f"{tot} گزارش",
                f"✅ {pos}  ❌ {neg}  ⚖️ {mix}",
                jdate,
            ])

        label = str(sq.get("label") or "").strip()
        caption = f"📊 مقایسه آماری: {label}" if label else "📊 مقایسه آماری گزینه‌های یافت‌شده"
        tables.append(
            _render_table_html(
                headers,
                rows,
                aligns=["right", "center", "center", "center"],
                caption=caption,
            )
        )
    return "\n".join(tables)


def _collect_unique_quotes(step3_execution: dict[str, Any], *, max_quotes: int = 6) -> list[dict[str, Any]]:
    """Collect deduplicated verbatim student quotes (or fallback threads) ordered as ranked."""
    seen_keys: set[tuple[Any, str]] = set()
    quotes: list[dict[str, Any]] = []

    def _add_quote(msg_id: Any, sender: str, date_val: Any, text: str, reactions: int = 0) -> None:
        clean_txt = (text or "").strip()
        if not clean_txt:
            return
        dedup_key = (msg_id, clean_txt[:80])
        if dedup_key in seen_keys:
            return
        seen_keys.add(dedup_key)
        quotes.append(
            {
                "sender": sender or "دانشجو",
                "date_raw": date_val,
                "text": clean_txt,
                "reactions": int(reactions or 0),
            }
        )

    for sq in step3_execution.get("subquery_results") or []:
        for c in sq.get("claims") or []:
            for q in c.get("source_quotes") or []:
                rx = int(q.get("like_reactions") or 0) + int(q.get("heart_reactions") or 0) - int(q.get("dislike_reactions") or 0)
                _add_quote(q.get("message_id"), str(q.get("sender_name") or "دانشجو"), q.get("date"), str(q.get("text") or ""), rx)
                if len(quotes) >= max_quotes:
                    return quotes
        for cand in sq.get("discovered_candidates") or []:
            for c in cand.get("claims") or []:
                for q in c.get("source_quotes") or []:
                    rx = int(q.get("like_reactions") or 0) + int(q.get("heart_reactions") or 0) - int(q.get("dislike_reactions") or 0)
                    _add_quote(q.get("message_id"), str(q.get("sender_name") or "دانشجو"), q.get("date"), str(q.get("text") or ""), rx)
                    if len(quotes) >= max_quotes:
                        return quotes

    if not quotes:
        for fb in step3_execution.get("fallback_threads") or []:
            _add_quote(fb.get("id"), str(fb.get("sender_name") or "دانشجو"), fb.get("date"), str(fb.get("text") or ""), 0)
            if len(quotes) >= max_quotes:
                break

    return quotes


def _render_quotes_details_html(quotes: list[dict[str, Any]]) -> str:
    if not quotes:
        return ""
    count_fa = to_persian_digits(str(len(quotes)))
    blocks = [f"<details><summary>📚 نقل‌قول‌های مستند دانشجویان ({count_fa} مورد • تاریخ شمسی)</summary>"]
    for q in quotes:
        txt = q["text"]
        if len(txt) > 380:
            txt = txt[:380].rstrip() + "…"
        body = html.escape(txt, quote=True).replace("\n", "<br>")
        sender = html.escape(q["sender"], quote=True)
        pretty_j = format_jalali_pretty(q["date_raw"], persian_digits=True)
        slash_j = format_jalali_date(q["date_raw"], persian_digits=True)
        date_label = f"{pretty_j} ({slash_j})" if pretty_j != "-" and slash_j != "-" else (pretty_j if pretty_j != "-" else slash_j)
        rx_part = f" • 👍 {to_persian_digits(str(q['reactions']))}" if q["reactions"] > 0 else ""
        blocks.append(
            f'<blockquote expandable>«{body}»<cite>👤 {sender} • 📅 {html.escape(date_label, quote=True)}{rx_part}</cite></blockquote>'
        )
    blocks.append("</details>")
    return "\n".join(blocks)


def _render_warnings_details_html(result: dict[str, Any], *, open_by_default: bool = False) -> str:
    plan = result.get("plan") or {}
    step3 = result.get("step3_execution") or {}

    warnings: list[str] = []
    unmatched = plan.get("unmatched_entity_mentions") or []
    if unmatched:
        warnings.append("موارد یافت‌نشده در فهرست موجودیت‌های آرشیو: " + "، ".join(str(u) for u in unmatched))

    for sq in step3.get("subquery_results") or []:
        for w in sq.get("warnings") or []:
            w_str = str(w).strip()
            if w_str and w_str not in warnings:
                warnings.append(w_str)

    if not warnings:
        return ""

    open_attr = " open" if open_by_default else ""
    items = "".join(f"<li>{html.escape(w, quote=True)}</li>" for w in warnings[:6])
    return f"<details{open_attr}><summary>⚠️ نکات پوشش و دقت داده‌ها</summary><ul>{items}</ul></details>"


def _utf8_safe_callback(data: str) -> str:
    raw = data.encode("utf-8")
    if len(raw) <= 64:
        return data
    return raw[:64].decode("utf-8", errors="ignore")


def _build_action_buttons_html(
    answer_text: str,
    result: dict[str, Any],
    *,
    action_token: str | None = None,
) -> str:
    """Build TG-13 in-message `<tg-button-row>` action buttons."""
    rows: list[str] = []

    if action_token:
        cand_buttons: list[str] = []
        candidates = extract_followup_candidates(result, limit=3)
        for idx, cand in enumerate(candidates):
            name = str(cand.get("canonical_name") or "").strip()
            if not name:
                continue
            short_name = name if len(name) <= 22 else name[:21].rstrip() + "…"
            cb_data = html.escape(_utf8_safe_callback(f"rf:{action_token}:c:{idx}"), quote=True)
            label = html.escape(f"🔎 {short_name}", quote=True)
            cand_buttons.append(
                f'<tg-button type="callback_data" style="primary" data="{cb_data}">{label}</tg-button>'
            )
        if cand_buttons:
            rows.append(f'<tg-button-row align="center">{"".join(cand_buttons)}</tg-button-row>')

    utility_buttons: list[str] = []
    plain_summary = _strip_markdown_plain(answer_text)
    if plain_summary:
        copy_val = plain_summary[:MAX_COPY_TEXT_CHARS].strip()
        if copy_val:
            utility_buttons.append(
                f'<tg-button type="copy_text" style="primary" text="{html.escape(copy_val, quote=True)}">📋 کپی خلاصه</tg-button>'
            )

    if action_token:
        cb_ask = html.escape(_utf8_safe_callback(f"rf:{action_token}:ask"), quote=True)
        cb_new = html.escape(_utf8_safe_callback(f"rf:{action_token}:new"), quote=True)
        utility_buttons.append(f'<tg-button type="callback_data" style="link" data="{cb_ask}">🔍 سؤال جدید</tg-button>')
        utility_buttons.append(f'<tg-button type="callback_data" style="link" data="{cb_new}">🆕 گفتگوی جدید</tg-button>')

    if utility_buttons:
        rows.append(f'<tg-button-row align="center">{"".join(utility_buttons)}</tg-button-row>')

    return "\n".join(rows)


def extract_followup_candidates(result: dict[str, Any], *, limit: int = 3) -> list[dict[str, Any]]:
    """Extract top discovered candidates (or resolved entities) for quick drill-down buttons."""
    step3 = result.get("step3_execution") or {}
    seen: set[int] = set()
    out: list[dict[str, Any]] = []

    for sq in step3.get("subquery_results") or []:
        for c in sq.get("discovered_candidates") or []:
            eid = c.get("entity_id")
            if eid is not None and int(eid) not in seen:
                seen.add(int(eid))
                out.append(
                    {
                        "entity_id": int(eid),
                        "canonical_name": str(c.get("canonical_name") or ""),
                        "entity_type": c.get("entity_type"),
                    }
                )
                if len(out) >= limit:
                    return out

    for ent in result.get("resolved_entities") or []:
        eid = ent.get("entity_id")
        if eid is not None and int(eid) not in seen:
            seen.add(int(eid))
            out.append(
                {
                    "entity_id": int(eid),
                    "canonical_name": str(ent.get("canonical_name") or ""),
                    "entity_type": ent.get("entity_type"),
                }
            )
            if len(out) >= limit:
                break

    return out


def build_pipeline_rich_message(
    answer_text: str,
    result: dict[str, Any],
    *,
    action_token: str | None = None,
) -> InputRichMessage:
    """
    Compose a complete Telegram TG-13 `InputRichMessage` for a pipeline QA response.
    """
    step3 = result.get("step3_execution") or {}
    claims_kept = int(result.get("total_claims_kept") or 0)
    fallback_count = int(result.get("fallback_count") or 0)
    elapsed_ms = float(result.get("total_elapsed_ms") or 0.0)

    body_html = markdown_to_rich_html(answer_text)
    if not body_html:
        body_html = f"<p>{html.escape(answer_text or '', quote=True)}</p>"

    sections: list[str] = [body_html]

    # Add native comparison table if discovery mode found >= 2 candidates and LLM didn't emit a table
    if "<table" not in body_html:
        disc_table = _build_discovery_table_html(step3)
        if disc_table:
            sections.append(disc_table)

    quotes = _collect_unique_quotes(step3, max_quotes=6)
    quotes_html = _render_quotes_details_html(quotes)
    if quotes_html:
        sections.append(quotes_html)

    warnings_html = _render_warnings_details_html(
        result, open_by_default=(claims_kept == 0 and fallback_count == 0)
    )
    if warnings_html:
        sections.append(warnings_html)

    # Subtle telemetry footer
    if claims_kept > 0 or fallback_count > 0:
        footer_parts: list[str] = []
        if claims_kept > 0:
            footer_parts.append(f"🔎 {to_persian_digits(str(claims_kept))} ادعای بررسی‌شده")
        elif fallback_count > 0:
            footer_parts.append(f"🔎 {to_persian_digits(str(fallback_count))} پیام مرتبط")
        if quotes:
            footer_parts.append(f"💬 {to_persian_digits(str(len(quotes)))} نقل‌قول مستند")
        if elapsed_ms > 0:
            sec_str = to_persian_digits(f"{elapsed_ms / 1000.0:.1f}")
            footer_parts.append(f"⏱ {sec_str} ثانیه")
        footer_parts.append("📅 تاریخ‌ها به تقویم هجری شمسی")
        sections.append(f"<footer>{' • '.join(footer_parts)}</footer>")

    buttons_html = _build_action_buttons_html(answer_text, result, action_token=action_token)
    if buttons_html:
        sections.append(buttons_html)

    full_html = "\n".join(sections)

    # Guard against Telegram's 32,768 char limit by trimming quotes drawer first if ever exceeded
    if len(full_html) > MAX_RICH_CHARS and quotes:
        for limit in (3, 1, 0):
            trimmed_quotes = _render_quotes_details_html(quotes[:limit]) if limit > 0 else ""
            rebuilt = [s for s in sections if s != quotes_html]
            if trimmed_quotes:
                rebuilt.insert(min(2, len(rebuilt)), trimmed_quotes)
            full_html = "\n".join(rebuilt)
            if len(full_html) <= MAX_RICH_CHARS:
                break

    if len(full_html) > MAX_RICH_CHARS:
        # Last-resort safe trim on body_html before remaining sections
        safe_body = html.escape(_strip_markdown_plain(answer_text)[: MAX_RICH_CHARS - 2500], quote=True)
        full_html = f"<p>{safe_body}</p>\n{buttons_html}".strip()

    return InputRichMessage(html=full_html, is_rtl=True)


def build_simple_rich_message(
    text: str,
    *,
    action_token: str | None = None,
) -> InputRichMessage:
    """Build a clean TG-13 `InputRichMessage` for greetings, out-of-scope, or brief replies."""
    body_html = markdown_to_rich_html(text)
    if not body_html:
        body_html = f"<p>{html.escape(text or '', quote=True)}</p>"

    parts = [body_html]
    if action_token:
        cb_ask = html.escape(_utf8_safe_callback(f"rf:{action_token}:ask"), quote=True)
        parts.append(
            f'<tg-button-row align="center">'
            f'<tg-button type="callback_data" style="primary" data="{cb_ask}">🔍 پرسیدن سؤال</tg-button>'
            f"</tg-button-row>"
        )

    return InputRichMessage(html="\n".join(parts), is_rtl=True)
