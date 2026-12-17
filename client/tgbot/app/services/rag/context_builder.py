"""
Structured context serializer converting `QueryPlan` + `ExecutionResult` into
token-budgeted, sectioned Persian context with verbatim student quotes.
"""

from __future__ import annotations

from .claim_executor import (
    DiscoveredCandidateSummary,
    ExecutedClaim,
    ExecutionResult,
    SubQueryExecutionResult,
    _format_date,
)
from .jalali import format_jalali_date
from .planner_schemas import QueryPlan

SENTIMENT_FA: dict[str, str] = {
    "positive": "مثبت",
    "negative": "منفی",
    "neutral": "خنثی",
    "mixed": "مختلط",
}

CLAIM_TYPE_FA: dict[str, str] = {
    "fact": "اطلاعات/واقعیت",
    "opinion": "دیدگاه",
    "experience": "تجربه",
    "recommendation": "توصیه",
    "warning": "هشدار",
    "question": "سؤال",
    "rumor": "شایعه",
    "announcement": "اطلاعیه",
    "other": "سایر",
}


def _format_claim_block(claim: ExecutedClaim, idx: int) -> str:
    ctype = CLAIM_TYPE_FA.get(claim.claim_type or "", claim.claim_type or "گزارش")
    sent = SENTIMENT_FA.get(claim.sentiment or "", claim.sentiment or "نامشخص")
    date_str = _format_date(claim.latest_date)
    topics_str = "، ".join(claim.matched_topics[:3]) if claim.matched_topics else "-"
    support_note = f" | تکرار مشابه: {claim.support_count} مورد" if claim.support_count > 1 else ""
    rx_note = f" | واکنش مثبت: {claim.net_reactions}" if claim.net_reactions > 0 else ""

    lines = [
        f"{idx}. [{ctype} | {sent} | موضوع: {topics_str} | تاریخ: {date_str}{support_note}{rx_note}]",
        f"   ادعا: {claim.claim_text}",
    ]
    if claim.source_quotes:
        lines.append("   نقل‌قول دقیق دانشجویان:")
        for q in claim.source_quotes:
            snippet = q.text.replace("\n", " ").strip()
            if len(snippet) > 420:
                snippet = snippet[:420] + "…"
            lines.append(f"   - {q.sender_name} ({format_jalali_date(q.date_str)}): «{snippet}»")
    elif claim.evidence_basis:
        lines.append(f"   شواهد استخراج‌شده: {claim.evidence_basis}")
    return "\n".join(lines)


def _format_discovery_section(
    res: SubQueryExecutionResult,
    char_budget: int,
) -> str:
    parts: list[str] = [f"## {res.label}"]
    for w in res.warnings:
        parts.append(f"⚠️ نکته پوشش داده: {w}")

    cands: list[DiscoveredCandidateSummary] = res.discovered_candidates
    if not cands:
        parts.append("هیچ کاندیدای مستقیمی برای این بخش یافت نشد.")
        return "\n".join(parts)

    parts.append("### جدول مقایسه سریع کاندیداهای یافت‌شده:")
    for rank, c in enumerate(cands, 1):
        desc_part = f" ({c.description})" if c.description else ""
        parts.append(
            f"{rank}. {c.canonical_name}{desc_part} — مجموع ادعا: {c.total_claims} "
            f"(مثبت: {c.pos_count} | منفی: {c.neg_count} | مختلط: {c.mix_count} | خنثی: {c.neu_count}) "
            f"| آخرین اشاره: {format_jalali_date(c.latest_date_str)}"
        )

    used = sum(len(p) + 1 for p in parts)
    per_cand_budget = max(550, (char_budget - used) // max(1, len(cands)))

    for rank, c in enumerate(cands, 1):
        cand_lines = [
            f"\n### جزئیات کاندید {rank}: {c.canonical_name}",
        ]
        cand_used = len(cand_lines[0])
        for idx, claim in enumerate(c.claims, 1):
            block = _format_claim_block(claim, idx)
            if cand_used + len(block) > per_cand_budget and idx > 1:
                break
            cand_lines.append(block)
            cand_used += len(block) + 1
        parts.append("\n".join(cand_lines))

    return "\n".join(parts)


def _format_standard_section(
    res: SubQueryExecutionResult,
    char_budget: int,
) -> str:
    parts: list[str] = [f"## بخش: {res.label}"]
    for w in res.warnings:
        parts.append(f"⚠️ نکته دقت و تطابق: {w}")

    if not res.claims:
        parts.append("در آرشیو ادعای مرتبطی برای این بخش پیدا نشد.")
        return "\n".join(parts)

    pos_c = sum(1 for c in res.claims if c.sentiment == "positive")
    neg_c = sum(1 for c in res.claims if c.sentiment == "negative")
    mix_c = sum(1 for c in res.claims if c.sentiment == "mixed")
    neu_c = sum(1 for c in res.claims if c.sentiment == "neutral")
    parts.append(
        f"خلاصه آماری ادعاهای منتخب ({len(res.claims)} ادعا): "
        f"مثبت={pos_c} | منفی={neg_c} | مختلط={mix_c} | خنثی={neu_c}"
    )

    used = sum(len(p) + 1 for p in parts)
    for idx, claim in enumerate(res.claims, 1):
        block = _format_claim_block(claim, idx)
        if used + len(block) > char_budget and idx > 1:
            break
        parts.append(block)
        used += len(block) + 1

    return "\n".join(parts)


def format_claim_context(
    plan: QueryPlan,
    execution: ExecutionResult,
    *,
    max_total_chars: int = 14000,
) -> str:
    """
    Serialize `QueryPlan` + `ExecutionResult` into balanced, grounded Persian sections
    for `generate_answer`.
    """
    sections: list[str] = []
    if plan.synthesis_instructions:
        sections.append(f"🎯 راهنمای ترکیب و نتیجه‌گیری: {plan.synthesis_instructions}")
    if plan.unmatched_entity_mentions:
        sections.append(
            "⚠️ اسامی/موارد زیر در فهرست موجودیت‌های ساختاریافته آرشیو یافت نشدند: "
            + "، ".join(plan.unmatched_entity_mentions)
        )

    num_sq = max(1, len(execution.subquery_results))
    per_sq_budget = max(2000, (max_total_chars - 500) // num_sq)

    for res in execution.subquery_results:
        if res.mode == "discovery":
            sections.append(_format_discovery_section(res, per_sq_budget))
        else:
            sections.append(_format_standard_section(res, per_sq_budget))

    if execution.total_claims_kept == 0 and execution.fallback_threads:
        fb_lines = ["## پیام‌های خام یافت‌شده در جستجوی پشتیبان آرشیو:"]
        for idx, msg in enumerate(execution.fallback_threads[:5], 1):
            fb_lines.append(
                f"{idx}. {msg['sender_name']} ({format_jalali_date(msg['date'])}): «{msg['text'][:450]}»"
            )
        sections.append("\n".join(fb_lines))

    return "\n\n".join(sections).strip()
