"""
QA Pipeline — Claim-Graph & Hybrid Query Planner RAG for QUT Semantic QA.

Replaces the legacy message-only vector RAG with:
  1. Grounded Catalog Pre-Linking (`CatalogIndex` + Diba-Embed + RapidFuzz)
  2. Adaptive Hybrid Query Planner (Fast Path vs Gemini 2.5 Flash via `llm-proxy`)
  3. Multi-Strategy Claim-Graph Retrieval, Reranking & Verbatim Quote Hydration
  4. Grounded Answer Generation via Chat LLM (`/v1/chat/completions`)
"""

from __future__ import annotations

import logging
import time
from typing import Any

import aiohttp
from tortoise import Tortoise

from app.core.config import settings
from app.messages import NO_EVIDENCE
from app.services.rag import (
    CatalogIndex,
    IntakeDecision,
    PipelineConfig,
    PipelineTracer,
    QueryPlan,
    apply_clarification_selection,
    classify_message_intake,
    fallback_direct_reply,
    generate_direct_llm_reply,
    post_chat_completion,
    run_claim_rag,
)
from app.services.rag.query_planner import GREETING_ONLY_RE

logger = logging.getLogger(__name__)

_CATALOG_CACHE: CatalogIndex | None = None


def get_catalog_index() -> CatalogIndex:
    """Return process-wide TTL-cached `CatalogIndex` backed by persistent cache_dir."""
    global _CATALOG_CACHE
    if (
        _CATALOG_CACHE is None
        or _CATALOG_CACHE.ttl_sec != settings.catalog_refresh_ttl_sec
        or str(_CATALOG_CACHE.cache_dir) != str(settings.catalog_cache_dir)
    ):
        _CATALOG_CACHE = CatalogIndex(
            ttl_sec=settings.catalog_refresh_ttl_sec,
            cache_dir=settings.catalog_cache_dir,
        )
    return _CATALOG_CACHE


def build_pipeline_config(
    *,
    top_n: int | None = None,
    embed_api_key: str | None = None,
    planner_api_key: str | None = None,
    decider_api_key: str | None = None,
    decider_model: str | None = None,
    chat_api_key: str | None = None,
    chat_model: str | None = None,
    enable_intake_gate: bool | None = None,
) -> PipelineConfig:
    """Construct `PipelineConfig` from `settings` and optional per-call overrides."""
    return PipelineConfig(
        diba_embed_url=settings.diba_embed_url,
        diba_embed_api_key=embed_api_key if embed_api_key is not None else settings.effective_embed_api_key,
        planner_url=settings.planner_url,
        planner_model=settings.planner_model,
        planner_api_key=planner_api_key if planner_api_key is not None else settings.effective_planner_api_key,
        planner_mode=settings.planner_mode,
        planner_timeout_sec=settings.planner_timeout_sec,
        decider_url=settings.decider_url,
        decider_model=decider_model or settings.decider_model,
        decider_api_key=decider_api_key if decider_api_key is not None else settings.effective_decider_api_key,
        use_decider_on_borderline=settings.use_decider_on_borderline,
        chat_url=settings.chat_url,
        chat_model=chat_model or settings.chat_model,
        chat_api_key=chat_api_key if chat_api_key is not None else settings.effective_chat_api_key,
        enable_intake_gate=(
            settings.enable_intake_gate if enable_intake_gate is None else enable_intake_gate
        ),
        intake_gate_mode=settings.intake_gate_mode,
        intake_gate_url=settings.intake_gate_url,
        intake_gate_model=settings.intake_gate_model,
        intake_gate_api_key=settings.intake_gate_api_key,
        intake_gate_timeout_sec=settings.intake_gate_timeout_sec,
        ambiguity_mode=settings.ambiguity_mode,
        catalog_refresh_ttl_sec=settings.catalog_refresh_ttl_sec,
        default_claims_per_subquery=max(4, top_n if top_n is not None else settings.top_n_results),
        db_connection_name="ai_data",
    )


async def resolve_interactive_clarification(
    plan_dict: dict[str, Any],
    group_index: int,
    selected_entity_ids: list[int],
) -> QueryPlan:
    """Apply user button choice onto a pending `QueryPlan` against the live catalog."""
    catalog = get_catalog_index()
    conn = Tortoise.get_connection("ai_data")
    if catalog.is_stale:
        await catalog.ensure_loaded(conn, embed_client=None)
    cfg = build_pipeline_config()
    plan = QueryPlan.model_validate(plan_dict)
    return apply_clarification_selection(plan, group_index, selected_entity_ids, catalog, cfg)


async def generate_answer(
    session: aiohttp.ClientSession,
    query: str,
    context_text: str,
    plan: dict[str, Any],
    *,
    api_key: str | None = None,
    model_name: str | None = None,
    system_prompt: str | None = None,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """
    Generate rich, grounded Telegram response from structured Claim-Graph context
    and verbatim student quotes.
    """
    effective_key = api_key if api_key is not None else settings.effective_chat_api_key

    default_system_prompt = (
        "شما یک راهنمای صمیمی، دقیق و باتجربه برای دانشجویان دانشگاه صنعتی قم (QUT) هستید؛ "
        "دقیقاً مانند یک دانشجوی سال‌بالایی آگاه که در تلگرام به سؤال هم‌دانشگاهی‌اش پاسخ می‌دهد.\n\n"
        "قوانین الزامی ساختار، دقت و لحن پاسخ:\n"
        "۱. شروع صمیمی و مستقیم (Conversational Opening):\n"
        "   - از همان جملهٔ اول جواب سؤال را بدهید. فارسی محاوره‌ای خوانا بنویسید و دانشجو را مفرد خطاب کنید. "
        "اگر فقط یک نفر تجربه‌ای گفته، نظر او را به همه تعمیم ندهید.\n"
        "۲. اتکای مطلق به داده‌های ساختاریافته و نقل‌قول دقیق (Strict Grounding & Verbatim Quotes):\n"
        "   - تمام ادعاها، آمار (مثبت/منفی) و مقایسه‌ها باید منحصراً بر اساس بخش‌های ارسالی باشد؛ به هیچ وجه اطلاعات، نمره یا نقل‌قول خیالی نسازید.\n"
        "   - تمام تاریخ‌های داده‌شده در آرشیو به تقویم **هجری شمسی (Jalali)** هستند؛ هنگام اشاره به تاریخ پیام یا جدید/قدیمی بودن نظرات، حتماً تاریخ را به‌صورت شمسی ذکر کنید.\n"
        "   - اگر در داده‌ها کاندیداهای متعددی مقایسه شده‌اند (مثل انتخاب استاد برای یک درس)، برای هر گزینه با تیتر `###` و بولت‌پوینت (`- `) به‌صورت منظم و مجزا جمع‌بندی کنید و گزینه‌های پرطرفدارتر را بر اساس تعداد گزارش‌ها و تاریخ جدیدتر برجسته کنید.\n"
        "   - برای نقل‌قول از پیام‌های واقعی دانشجویان، متن دقیقِ داخل بخش «نقل‌قول دقیق دانشجویان» را بدون تغییر همراه با نام و تاریخ شمسی در قالب نقل‌قول بیاورید:\n"
        "     *نام فرستنده (تاریخ شمسی):*\n"
        "     > متن دقیق پیام بدون تغییر\n"
        "۳. قالب‌بندی جذاب و خوانا:\n"
        "   - برای بخش‌بندی از تیترهای کوتاه (`### تیتر`)، بولت‌پوینت (`- `)، برجسته‌سازی نکات کلیدی با `**مهم**` یا `==نکته کلیدی==` استفاده کنید تا متن چشم‌نواز و سریع‌خوان باشد.\n"
        "۴. شفافیت در محدودیت داده (Honesty About Warnings):\n"
        "   - اگر هشداری درباره قدیمی‌بودن تاریخ پیام‌ها، عدم تطابق مستقیم استاد و درس (یا یافت‌نشدن اسم در آرشیو) در داده‌ها ذکر شده، حتماً صادقانه به دانشجو یادآوری کنید.\n"
        "۵. عدم ذکر شناسه‌های عددی داخلی:\n"
        "   - به هیچ عنوان شناسه عددی پیام، گفتگو یا ادعا (مثل #123 یا claim_id) را در متن پاسخ ننویسید.\n"
        "۶. جمع‌بندی نهایی در انتهای پیام:\n"
        "   - برای پاسخ‌های مقایسه‌ای یا چندبخشی، در پایان یک نکتهٔ عملی با عنوان «📌 **جمع‌بندی:**» بیاورید. پاسخ کوتاه به جمع‌بندی نیاز ندارد."
    )
    effective_system_prompt = system_prompt or default_system_prompt
    rewritten = plan.get("rewritten_query") or query

    user_prompt = (
        f"پرسش اصلی کاربر:\n{query}\n"
        f"(تفسیر ساختاری پرسش: {rewritten})\n\n"
        f"════════════════════════════════════════════════════════════\n"
        f"داده‌های ساختاری، ادعاها و نقل‌قول‌های مستند از آرشیو QUT (تاریخ‌ها شمسی):\n"
        f"════════════════════════════════════════════════════════════\n"
        f"{context_text}\n\n"
        f"════════════════════════════════════════════════════════════\n"
        "دستور کار پاسخ‌گویی:\n"
        "۱. با لحن صمیمی دانشجویی شروع کنید.\n"
        "۲. اگر چند گزینه یا بخش وجود دارد (مقایسه اساتید یا چند زیرسؤال)، هر بخش را با تیتر `###` و بولت‌پوینت شفاف تفکیک کنید.\n"
        "۳. نقل‌قول‌های واقعی دانشجویان را دقیق و بدون تحریف با ذکر نام فرستنده و تاریخ شمسی و علامت > در ابتدای خط قرار دهید.\n"
        "۴. نکات کلیدی و نتیجه‌گیری‌های مهم را با `==...==` یا `**...**` برجسته کنید و تاریخ‌ها را فقط به هجری شمسی بنویسید.\n"
        "۵. هیچ شناسه عددی (#id) ننویسید و نکات هشدار پوشش داده را در صورت وجود صادقانه ذکر کنید.\n"
        "۶. در پاسخ چندبخشی، جمع‌بندی عملی را با عنوان 📌 **جمع‌بندی:** بنویسید."
    )

    return await post_chat_completion(
        session,
        chat_url=settings.chat_url,
        model_name=model_name or settings.chat_model,
        system_prompt=effective_system_prompt,
        user_prompt=user_prompt,
        api_key=effective_key,
        temperature=0.55,
        max_tokens=1800,
        timeout_sec=timeout_sec,
    )


async def generate_direct_llm_response(
    session: aiohttp.ClientSession,
    query: str,
    config: PipelineConfig,
    *,
    intent: str = "unrelated",
    conversation_history: list[dict[str, Any]] | None = None,
    system_prompt: str | None = None,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Generate a direct Chat LLM answer when Stage 0B bypasses the RAG pipeline."""
    return await generate_direct_llm_reply(
        session,
        query,
        config,
        intent=intent,
        conversation_history=conversation_history,
        system_prompt=system_prompt,
        timeout_sec=timeout_sec,
    )


async def run_qa_pipeline(
    query: str,
    *,
    conversation_history: list[dict[str, Any]] | None = None,
    override_plan: dict[str, Any] | None = None,
    selected_entity_ids: list[int] | None = None,
    clarification_choices: list[list[int]] | None = None,
    top_n: int | None = None,
    embed_api_key: str | None = None,
    planner_api_key: str | None = None,
    decider_api_key: str | None = None,
    decider_model: str | None = None,
    chat_api_key: str | None = None,
    chat_model: str | None = None,
    system_prompt: str | None = None,
    enable_intake_gate: bool | None = None,
    tracer: PipelineTracer | None = None,
) -> dict[str, Any]:
    """
    Execute the complete Claim-Graph + Query Planner QA pipeline:
      0b. Pre-Pipeline Intake Gate (direct LLM bypass for greeting / spam / unrelated)
      1. Catalog Grounding (`CatalogIndex`)
      2. Hybrid Query Planning (Fast Path vs Gemini 2.5 Flash)
      3. Interactive Ambiguity Pause OR Claim-Graph Execution + Quote Hydration
      4. Grounded Answer Generation (`generate_answer`)
    """
    total_t0 = time.time()
    config = build_pipeline_config(
        top_n=top_n,
        embed_api_key=embed_api_key,
        planner_api_key=planner_api_key,
        decider_api_key=decider_api_key,
        decider_model=decider_model,
        chat_api_key=chat_api_key,
        chat_model=chat_model,
        enable_intake_gate=enable_intake_gate,
    )
    parsed_override = QueryPlan.model_validate(override_plan) if override_plan else None
    is_resuming_clarification = bool(
        parsed_override is not None or selected_entity_ids or clarification_choices
    )

    intake_decision: IntakeDecision | None = None
    async with aiohttp.ClientSession() as session:
        if config.enable_intake_gate and not is_resuming_clarification:
            if tracer is not None:
                await tracer.start_step(
                    "0b_intake_gate",
                    {
                        "mode": config.intake_gate_mode,
                        "query_chars": len(query),
                    },
                )
            intake_decision = await classify_message_intake(
                session,
                query,
                config,
                conversation_history=conversation_history,
            )
            if tracer is not None:
                await tracer.end_step(
                    "0b_intake_gate",
                    elapsed_ms=intake_decision.elapsed_ms,
                    details=intake_decision.to_dict(),
                )

            if not intake_decision.requires_pipeline:
                if tracer is not None:
                    tracer.mode_label = f"direct_llm ({intake_decision.intent})"
                    await tracer.start_step(
                        "5_direct_llm_answer",
                        {
                            "intent": intake_decision.intent,
                            "source": intake_decision.source,
                            "chat_url": config.chat_url,
                            "chat_model": config.chat_model,
                        },
                    )
                step5 = await generate_direct_llm_response(
                    session,
                    query,
                    config,
                    intent=intake_decision.intent,
                    conversation_history=conversation_history,
                )
                if tracer is not None:
                    await tracer.end_step(
                        "5_direct_llm_answer",
                        status="done" if step5.get("success") else "failed",
                        elapsed_ms=step5.get("elapsed_ms"),
                        details={
                            "model": step5.get("model", config.chat_model),
                            "answer_chars": len(step5.get("answer") or ""),
                            "success": step5.get("success", False),
                            "error": step5.get("error"),
                        },
                    )
                gen_error = step5.get("error") if not step5.get("success") else None
                if not step5.get("success"):
                    step5["answer"] = fallback_direct_reply(intake_decision.intent)

                return {
                    "success": True,
                    "intake_bypassed": True,
                    "intake_decision": intake_decision.to_dict(),
                    "is_out_of_scope": True,
                    "needs_clarification": False,
                    "ambiguous_groups": [],
                    "resolved_entities": [],
                    "total_claims_kept": 0,
                    "fallback_count": 0,
                    "context_text": "",
                    "plan": {
                        "mode": "out_of_scope",
                        "planner_source": intake_decision.source,
                        "intent": intake_decision.intent,
                        "rewritten_query": query,
                        "sub_queries": [],
                    },
                    "step5_generation": step5,
                    "answer": step5.get("answer", ""),
                    "generation_error": gen_error,
                    "flow_summary": tracer.to_result_payload() if tracer is not None else {},
                    "total_elapsed_ms": round((time.time() - total_t0) * 1000, 2),
                }
        elif tracer is not None:
            skip_reason = "resuming clarification" if is_resuming_clarification else "disabled in config"
            await tracer.skip_step("0b_intake_gate", skip_reason)

        conn = Tortoise.get_connection("ai_data")
        catalog = get_catalog_index()
        rag_res = await run_claim_rag(
            conn,
            session,
            query,
            config,
            catalog=catalog,
            conversation_history=conversation_history,
            override_plan=parsed_override,
            selected_entity_ids=selected_entity_ids,
            clarification_choices=clarification_choices,
            tracer=tracer,
        )

        # Interactive disambiguation required -> return immediately for inline buttons
        if rag_res.get("needs_clarification"):
            if tracer is not None:
                await tracer.skip_step("5_answer_generation", "awaiting interactive clarification")
            return {
                **rag_res,
                "step5_generation": {"success": True, "answer": "", "elapsed_ms": 0},
                "answer": "",
                "generation_error": None,
                "flow_summary": tracer.to_result_payload() if tracer is not None else {},
                "total_elapsed_ms": round((time.time() - total_t0) * 1000, 2),
            }

        # Out-of-scope / greeting fast reply
        if rag_res.get("is_out_of_scope"):
            if GREETING_ONLY_RE.match(query.strip()):
                oos_msg = (
                    "سلام 👋 دنبال تجربهٔ بچه‌های صنعتی قم دربارهٔ چی می‌گردی؟ "
                    "مثلاً بپرس «بچه‌ها برای ترم اول چه درس‌هایی پیشنهاد کردن؟»"
                )
            else:
                oos_msg = (
                    "جواب این سؤال از گفت‌وگوهای بچه‌های صنعتی قم درنمیاد. "
                    "می‌تونی دربارهٔ تجربه‌شون از کلاس‌ها، انتخاب واحد یا امکانات دانشگاه بپرسی."
                )
            if tracer is not None:
                await tracer.skip_step("5_answer_generation", "out_of_scope fast reply")
            return {
                **rag_res,
                "step5_generation": {"success": True, "answer": oos_msg, "model": "planner-gate", "elapsed_ms": 0},
                "answer": oos_msg,
                "generation_error": None,
                "flow_summary": tracer.to_result_payload() if tracer is not None else {},
                "total_elapsed_ms": round((time.time() - total_t0) * 1000, 2),
            }

        has_evidence = rag_res.get("total_claims_kept", 0) > 0 or rag_res.get("fallback_count", 0) > 0
        if has_evidence and rag_res.get("context_text"):
            if tracer is not None:
                await tracer.start_step(
                    "5_answer_generation",
                    {
                        "chat_url": settings.chat_url,
                        "chat_model": chat_model or settings.chat_model,
                        "context_chars": len(rag_res["context_text"]),
                    },
                )
            step5 = await generate_answer(
                session,
                query,
                rag_res["context_text"],
                rag_res["plan"],
                api_key=chat_api_key,
                model_name=chat_model,
                system_prompt=system_prompt,
            )
            if tracer is not None:
                await tracer.end_step(
                    "5_answer_generation",
                    status="done" if step5.get("success") else "failed",
                    elapsed_ms=step5.get("elapsed_ms"),
                    details={
                        "model": step5.get("model", chat_model or settings.chat_model),
                        "answer_chars": len(step5.get("answer") or ""),
                        "success": step5.get("success", False),
                        "error": step5.get("error"),
                    },
                )
            if not step5["success"]:
                step5["answer"] = (
                    "چند پیام مرتبط پیدا کردم، ولی نتونستم جواب رو آماده کنم. "
                    "چند لحظهٔ دیگه همین سؤال رو دوباره بفرست."
                )
        else:
            if tracer is not None:
                await tracer.skip_step("5_answer_generation", "no claims or fallback evidence found")
            step5 = {
                "success": True,
                "answer": NO_EVIDENCE,
                "model": "none",
                "elapsed_ms": 0,
            }

    return {
        **rag_res,
        "intake_bypassed": False,
        "intake_decision": intake_decision.to_dict() if intake_decision is not None else None,
        "step5_generation": step5,
        "answer": step5.get("answer", ""),
        "generation_error": step5.get("error") if not step5.get("success") else None,
        "flow_summary": tracer.to_result_payload() if tracer is not None else {},
        "total_elapsed_ms": round((time.time() - total_t0) * 1000, 2),
    }
