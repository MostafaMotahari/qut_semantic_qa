"""
QA Pipeline — Claim-Graph & Hybrid Query Planner RAG for QUT Semantic QA.

Replaces the legacy message-only vector RAG with:
  1. Grounded Catalog Pre-Linking (`CatalogIndex` + Diba-Embed + RapidFuzz)
  2. Adaptive Hybrid Query Planner (Fast Path vs Gemini 2.5 Flash via `llm-proxy`)
  3. Multi-Strategy Claim-Graph Retrieval, Reranking & Verbatim Quote Hydration
  4. Grounded Answer Generation via Chat LLM (`/v1/chat/completions`)
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import aiohttp
from tortoise import Tortoise

from app.core.config import settings
from app.services.rag import (
    CatalogIndex,
    PipelineConfig,
    PipelineTracer,
    QueryPlan,
    apply_clarification_selection,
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


def _build_headers(api_key: str | None = None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        key = api_key.strip()
        headers["Authorization"] = key if key.startswith("Bearer ") else f"Bearer {key}"
    return headers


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
    url = settings.chat_url.rstrip("/")
    is_bedrock_converse = "/converse" in url
    if not (url.endswith("/chat/completions") or is_bedrock_converse or url.endswith("/invoke")):
        if url.endswith("/v1"):
            url = f"{url}/chat/completions"
        elif url.endswith("/openai"):
            url = f"{url}/v1/chat/completions"
        else:
            url = f"{url}/v1/chat/completions"

    effective_key = api_key if api_key is not None else settings.effective_chat_api_key
    headers = _build_headers(effective_key)

    default_system_prompt = (
        "شما یک راهنمای صمیمی، دقیق و باتجربه برای دانشجویان دانشگاه صنعتی قم (QUT) هستید؛ "
        "دقیقاً مانند یک دانشجوی سال‌بالایی آگاه که در تلگرام به سؤال هم‌دانشگاهی‌اش پاسخ می‌دهد.\n\n"
        "قوانین الزامی ساختار، دقت و لحن پاسخ:\n"
        "۱. شروع صمیمی و مستقیم (Conversational Opening):\n"
        "   - پاسخ را با لحنی خودمانی و روشن شروع کنید و در همان ابتدا تصویر کلی داده‌های یافت‌شده را خلاصه بگویید.\n"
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
        "   - در پایان حتماً یک نتیجه‌گیری کاربردی و منصفانه تحت عنوان «📌 **جمع‌بندی:**» ارائه دهید."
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
        "۶. در انتها جمع‌بندی عملی با عنوان 📌 **جمع‌بندی:** بنویسید."
    )

    effective_model = model_name or settings.chat_model
    if is_bedrock_converse:
        payload: dict[str, Any] = {
            "system": [{"text": effective_system_prompt}],
            "messages": [{"role": "user", "content": [{"text": user_prompt}]}],
            "inferenceConfig": {"maxTokens": 1800, "temperature": 0.55},
        }
    else:
        payload = {
            "model": effective_model,
            "messages": [
                {"role": "system", "content": effective_system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.55,
            "max_tokens": 1800,
        }

    def _extract_answer(data: dict[str, Any]) -> str | None:
        choices = data.get("choices", [])
        if choices and isinstance(choices, list) and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            if isinstance(msg, dict) and msg.get("content") is not None:
                return str(msg["content"]).strip()
        if "output" in data and isinstance(data["output"], dict):
            out_msg = data["output"].get("message")
            if isinstance(out_msg, dict):
                contents = out_msg.get("content", [])
                if contents and isinstance(contents, list) and isinstance(contents[0], dict):
                    if "text" in contents[0]:
                        return str(contents[0]["text"]).strip()
        if "content" in data and isinstance(data["content"], list) and len(data["content"]) > 0:
            if isinstance(data["content"][0], dict) and "text" in data["content"][0]:
                return str(data["content"][0]["text"]).strip()
        return None

    t0 = time.time()
    try:
        async with session.post(
            url,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=timeout_sec),
        ) as resp:
            elapsed = round((time.time() - t0) * 1000, 2)
            if resp.status == 200:
                data = await resp.json()
                answer_text = _extract_answer(data)
                if answer_text is not None:
                    return {
                        "success": True,
                        "answer": answer_text,
                        "model": data.get("model", effective_model),
                        "elapsed_ms": elapsed,
                    }
                return {
                    "success": False,
                    "error": f"Invalid response format: {data}",
                    "elapsed_ms": elapsed,
                }

            text = await resp.text()
            logger.error("Chat model HTTP %d error from %s: %s", resp.status, url, text)
            if resp.status == 400 and not is_bedrock_converse and ("max_completion_tokens" in text or "max_tokens" in text):
                alt_payload = dict(payload)
                alt_payload.pop("max_tokens", None)
                alt_payload["max_completion_tokens"] = 1800
                if "temperature" in text:
                    alt_payload.pop("temperature", None)
                async with session.post(
                    url,
                    json=alt_payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout_sec),
                ) as retry_resp:
                    if retry_resp.status == 200:
                        retry_data = await retry_resp.json()
                        retry_answer = _extract_answer(retry_data)
                        if retry_answer is not None:
                            return {
                                "success": True,
                                "answer": retry_answer,
                                "model": retry_data.get("model", effective_model),
                                "elapsed_ms": round((time.time() - t0) * 1000, 2),
                            }

            err_detail = text
            try:
                err_json = json.loads(text)
                if isinstance(err_json, dict) and isinstance(err_json.get("error"), dict):
                    err_detail = err_json["error"].get("message") or err_detail
            except Exception:
                pass
            return {
                "success": False,
                "error": f"HTTP {resp.status} from chat model: {err_detail}",
                "elapsed_ms": elapsed,
            }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
        }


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
    tracer: PipelineTracer | None = None,
) -> dict[str, Any]:
    """
    Execute the complete Claim-Graph + Query Planner QA pipeline:
      1. Catalog Grounding (`CatalogIndex`)
      2. Hybrid Query Planning (Fast Path vs Gemini 2.5 Flash)
      3. Interactive Ambiguity Pause OR Claim-Graph Execution + Quote Hydration
      4. Grounded Answer Generation (`generate_answer`)
    """
    total_t0 = time.time()
    conn = Tortoise.get_connection("ai_data")
    catalog = get_catalog_index()
    config = build_pipeline_config(
        top_n=top_n,
        embed_api_key=embed_api_key,
        planner_api_key=planner_api_key,
        decider_api_key=decider_api_key,
        decider_model=decider_model,
        chat_api_key=chat_api_key,
        chat_model=chat_model,
    )
    parsed_override = QueryPlan.model_validate(override_plan) if override_plan else None

    async with aiohttp.ClientSession() as session:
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
                    "سلام! 👋 من دستیار هوشمند پرسش‌ و پاسخ دانشگاه صنعتی قم (QUT) هستم.\n"
                    "می‌تونی درباره اساتید، انتخاب درس، امتحانات، قوانین آموزشی یا امکانات دانشگاه ازم بپرسی!"
                )
            else:
                oos_msg = (
                    "این سؤال در حیطه اطلاعات آرشیو دانشجویی دانشگاه صنعتی قم (اساتید، دروس، قوانین آموزشی و امکانات دانشگاه) نیست. "
                    "اگر پرسشی درباره دانشگاه یا دروس دارید، خوشحال می‌شم کمک کنم!"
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
                    "اطلاعات مرتبط در آرشیو پیدا شد، اما در ارتباط با مدل تولید پاسخ مشکلی پیش آمد. "
                    "لطفاً لحظاتی دیگر دوباره تلاش کنید."
                )
        else:
            if tracer is not None:
                await tracer.skip_step("5_answer_generation", "no claims or fallback evidence found")
            step5 = {
                "success": True,
                "answer": "متأسفانه اطلاعات مفیدی درباره این موضوع در آرشیو گفتگوهای دانشجویی پیدا نشد.",
                "model": "none",
                "elapsed_ms": 0,
            }

    return {
        **rag_res,
        "step5_generation": step5,
        "answer": step5.get("answer", ""),
        "generation_error": step5.get("error") if not step5.get("success") else None,
        "flow_summary": tracer.to_result_payload() if tracer is not None else {},
        "total_elapsed_ms": round((time.time() - total_t0) * 1000, 2),
    }
