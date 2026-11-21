"""
QA Pipeline — runs the full semantic search and pruning workflow.

Matches client/backend/pipeline/workflow.py:
  1. Embed the user query via diba-embed  (/v1/embeddings)
  2. Search the archive vector DB via pgvector (cosine distance)
  3. Reconstruct conversation threads via reply_root_id
  4. Prune with the mizan-decider choice model  (/v1/systemone)

This module talks directly to the AI data database (``ai_data`` connection)
and to the diba-embed / mizan-decider HTTP endpoints.
"""

import asyncio
import json
import logging
import time
from typing import Any

import aiohttp
from tortoise import Tortoise

from app.core.config import settings

logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_vector(vec: list[float]) -> str:
    return "[" + ",".join(map(str, vec)) + "]"


def _build_headers(api_key: str | None = None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        key = api_key.strip()
        if key:
            if key.startswith("Bearer "):
                headers["Authorization"] = key
            else:
                headers["Authorization"] = f"Bearer {key}"
    return headers


# ── Step 1: Embed Query ──────────────────────────────────────────────────────

async def embed_query(
    session: aiohttp.ClientSession,
    query: str,
    *,
    api_key: str | None = None,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Call diba-embed to get a 1024-dim vector for *query*."""
    base_url = settings.diba_embed_url.rstrip("/")
    if base_url.endswith("/v1/embeddings"):
        prefix = base_url[:-len("/v1/embeddings")]
        endpoints = [base_url, f"{prefix}/v1/embedding"]
    elif base_url.endswith("/v1/embedding"):
        prefix = base_url[:-len("/v1/embedding")]
        endpoints = [base_url, f"{prefix}/v1/embeddings"]
    else:
        endpoints = [f"{base_url}/v1/embeddings", f"{base_url}/v1/embedding", base_url]

    payload = {"input": query, "input_type": "query", "normalize": True}
    effective_key = api_key if api_key is not None else settings.effective_embed_api_key
    headers = _build_headers(effective_key)

    t0 = time.time()
    last_error = None
    for endpoint in endpoints:
        try:
            async with session.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout_sec),
            ) as resp:
                elapsed = round((time.time() - t0) * 1000, 2)
                if resp.status == 200:
                    data = await resp.json()
                    if (
                        isinstance(data, dict)
                        and "data" in data
                        and len(data["data"]) > 0
                        and "embedding" in data["data"][0]
                    ):
                        vec = data["data"][0]["embedding"]
                        return {"success": True, "embedding": vec, "dimension": len(vec), "elapsed_ms": elapsed}
                    return {"success": False, "error": f"Unexpected response: {data}", "elapsed_ms": elapsed}
                elif resp.status == 404:
                    last_error = f"HTTP 404 on {endpoint}"
                    continue
                else:
                    text = await resp.text()
                    return {"success": False, "error": f"HTTP {resp.status}: {text[:300]}", "elapsed_ms": elapsed}
        except Exception as exc:
            last_error = str(exc)
            if endpoint == endpoints[-1]:
                break

    return {"success": False, "error": f"Embedding failed: {last_error}", "elapsed_ms": round((time.time() - t0) * 1000, 2)}


# ── Step 2: Vector Search ────────────────────────────────────────────────────

async def search_vector_db(
    embedding: list[float],
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Search top-N messages in the AI data DB via pgvector cosine distance."""
    if limit is None:
        limit = settings.top_n_results

    t0 = time.time()
    conn = Tortoise.get_connection("ai_data")
    vec_str = _fmt_vector(embedding)

    sql = """
        SELECT
            m.id,
            m.date,
            m.text,
            m.normalized_text,
            m.reply_to_message_id,
            m.reply_root_id,
            u.title  AS sender_name,
            m.forwarded_from,
            1 - (m.embedding <=> $1::vector) AS similarity
        FROM message AS m
        LEFT JOIN "user" AS u ON u.id = m.user_id
        WHERE m.embedding IS NOT NULL
        ORDER BY m.embedding <=> $1::vector ASC
        LIMIT $2;
    """
    rows = await conn.execute_query_dict(sql, [vec_str, limit])
    elapsed = round((time.time() - t0) * 1000, 2)

    hits: list[dict[str, Any]] = []
    for r in rows:
        sim = float(r.get("similarity") or 0.0)
        date_val = r.get("date")
        date_str = date_val.strftime("%Y-%m-%d %H:%M") if hasattr(date_val, "strftime") else str(date_val or "-")

        hits.append({
            "id": r["id"],
            "similarity": round(sim, 4),
            "date": date_str,
            "sender_name": r.get("sender_name") or r.get("forwarded_from") or "ناشناس",
            "reply_to_message_id": r.get("reply_to_message_id"),
            "reply_root_id": r.get("reply_root_id"),
            "text": (r.get("text") or r.get("normalized_text") or "").strip(),
            "normalized_text": (r.get("normalized_text") or "").strip(),
        })

    return {"hits": hits, "count": len(hits), "elapsed_ms": elapsed}


# ── Step 3: Thread Reconstruction ────────────────────────────────────────────

async def reconstruct_threads(hits: list[dict[str, Any]]) -> dict[str, Any]:
    """Group hits by reply_root_id and fetch full conversation threads."""
    t0 = time.time()
    conn = Tortoise.get_connection("ai_data")

    roots_to_hits: dict[int, list[dict[str, Any]]] = {}
    for hit in hits:
        root_id = hit.get("reply_root_id") or hit["id"]
        roots_to_hits.setdefault(root_id, []).append(hit)

    threads: list[dict[str, Any]] = []

    for root_id, matched_hits in roots_to_hits.items():
        thread_sql = """
            SELECT
                m.id, m.date, m.text, m.normalized_text,
                m.reply_to_message_id, m.reply_root_id,
                u.title AS sender_name, m.forwarded_from,
                m.like_reactions, m.dislike_reactions, m.heart_reactions
            FROM message AS m
            LEFT JOIN "user" AS u ON u.id = m.user_id
            WHERE m.reply_root_id = $1
            ORDER BY m.date ASC, m.id ASC;
        """
        rows = await conn.execute_query_dict(thread_sql, [root_id])

        if not rows:
            single_sql = """
                SELECT
                    m.id, m.date, m.text, m.normalized_text,
                    m.reply_to_message_id, m.reply_root_id,
                    u.title AS sender_name, m.forwarded_from,
                    m.like_reactions, m.dislike_reactions, m.heart_reactions
                FROM message AS m
                LEFT JOIN "user" AS u ON u.id = m.user_id
                WHERE m.id = $1;
            """
            rows = await conn.execute_query_dict(single_sql, [root_id])

        matched_ids = {h["id"] for h in matched_hits}
        best_sim = max(h["similarity"] for h in matched_hits)

        messages_in_thread: list[dict[str, Any]] = []
        lines: list[str] = []

        for row in rows:
            mid = row["id"]
            date_val = row.get("date")
            date_str = date_val.strftime("%Y-%m-%d %H:%M") if hasattr(date_val, "strftime") else str(date_val or "-")
            sender = row.get("sender_name") or row.get("forwarded_from") or f"کاربر #{mid}"
            text = (row.get("text") or row.get("normalized_text") or "").strip()
            reply_to = row.get("reply_to_message_id")

            messages_in_thread.append({
                "id": mid,
                "date": date_str,
                "sender": sender,
                "text": text,
                "reply_to": reply_to,
                "is_semantic_hit": mid in matched_ids,
            })

            reply_tag = f" (در پاسخ به #{reply_to})" if reply_to else ""
            lines.append(f"[{sender} | #{mid}{reply_tag}]: {text}")

        threads.append({
            "root_id": root_id,
            "message_count": len(messages_in_thread),
            "matched_hits": matched_hits,
            "matched_hit_ids": list(matched_ids),
            "best_similarity": round(best_sim, 4),
            "messages": messages_in_thread,
            "combined_text": "\n".join(lines),
        })

    threads.sort(key=lambda t: t["best_similarity"], reverse=True)
    return {"threads": threads, "thread_count": len(threads), "elapsed_ms": round((time.time() - t0) * 1000, 2)}


# ── Step 4: Decider Pruning (/v1/systemone) ──────────────────────────────────

def _build_decider_payload(
    query: str,
    conversation_text: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Build /v1/systemone request body with strict Persian name-matching criteria."""
    instructions = (
        "آیا این گفتگو واقعاً حاوی اطلاعات مفید و مستقیماً مرتبط با پرسش کاربر است؟\n\n"
        "معیارهای حیاتی تصمیم‌گیری:\n"
        "۱. تطابق دقیق اسامی (بسیار مهم): به تفاوت نام افراد، اساتید، دروس و موضوعات دقت ویژه کنید. "
        "اگر گفتگو درباره شخص، استاد یا موضوع دیگری با نام مشابه است (مثلاً نام خانوادگی متفاوت یا شخص دیگر)، "
        "حتماً و بدون تردید باید نامرتبط (no) اعلام شود.\n"
        "۲. وجود اطلاعات مفید: گفتگو باید حاوی اطلاعات مفید، تجربه، توضیح یا پاسخ واقعی باشد. "
        "صرفاً پرسیدن مجدد سوال بدون دریافت پاسخ، یا پیام‌های عمومی و بی‌محتوا، مفید نیستند (no)."
    )
    criteria = {
        "yes": "بله، گفتگو دقیقاً درباره همان شخص/موضوع پرسش‌شده است و حاوی اطلاعات مفید و مرتبط است.",
        "no": "خیر، گفتگو نامرتبط است، یا درباره شخص یا موضوع دیگری با نام مشابه است، یا فاقد اطلاعات مفید است.",
    }
    payload: dict[str, Any] = {
        "state": {"user_query": query, "conversation": conversation_text},
        "questions": {
            "relevance_decision": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }
    effective_model = model or settings.decider_model
    if effective_model:
        payload["model"] = effective_model
    return payload


def _parse_decider_response(resp_json: dict[str, Any]) -> dict[str, Any]:
    """Parse /v1/systemone choice response into a simple verdict dict."""
    container = (
        resp_json.get("answers")
        or resp_json.get("questions")
        or resp_json.get("data")
        or resp_json
    )

    q_data = None
    if isinstance(container, dict):
        q_data = container.get("relevance_decision") or container.get("decision") or container.get("is_relevant")
        if not q_data:
            for v in container.values():
                if isinstance(v, dict):
                    q_data = v
                    break

    if not isinstance(q_data, dict):
        q_data = container if isinstance(container, dict) else {}

    choice = str(q_data.get("choice") or "").strip().lower()
    score = q_data.get("score")
    probs = q_data.get("probabilities") or {}

    is_relevant = False
    confidence = 0.5
    reason = ""

    if choice in ("yes", "relevant", "true", "1"):
        is_relevant = True
        confidence = float(probs.get(choice, probs.get("yes", 0.9))) if probs else 0.9
        reason = "مطابقت دقیق با پرسش و حاوی اطلاعات مفید."
    elif choice in ("no", "irrelevant", "false", "0"):
        is_relevant = False
        confidence = float(probs.get(choice, probs.get("no", 0.9))) if probs else 0.9
        reason = "نامرتبط یا فاقد اطلاعات مفید."
    elif score is not None:
        try:
            s_val = float(score)
            is_relevant = s_val >= 0.5
            confidence = s_val if is_relevant else (1.0 - s_val)
            reason = f"تصمیم بر اساس امتیاز {s_val:.2f}"
        except (ValueError, TypeError):
            is_relevant = False
    elif probs and isinstance(probs, dict):
        p_yes = float(probs.get("yes", probs.get("relevant", 0.0)))
        p_no = float(probs.get("no", probs.get("irrelevant", 0.0)))
        is_relevant = p_yes > p_no
        confidence = max(p_yes, p_no)
        reason = f"احتمال: بله={p_yes:.2f}, خیر={p_no:.2f}"
    else:
        is_relevant = False
        confidence = 0.0
        reason = "فرمت پاسخ مدل تصمیم‌گیر ناشناخته."

    return {
        "is_relevant": is_relevant,
        "verdict": "KEPT" if is_relevant else "PRUNED",
        "choice": choice or ("yes" if is_relevant else "no"),
        "confidence": round(confidence, 3),
        "reason": reason,
        "probabilities": probs,
    }


async def _evaluate_thread(
    session: aiohttp.ClientSession,
    query: str,
    thread: dict[str, Any],
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Send one thread to decider model (/v1/systemone)."""
    url = settings.decider_url.rstrip("/")
    if not (url.endswith("/v1/systemone") or url.endswith("/systemone")):
        url = f"{url}/v1/systemone"

    effective_key = api_key if api_key is not None else settings.effective_decider_api_key
    effective_model = model or settings.decider_model
    headers = _build_headers(effective_key)
    payload = _build_decider_payload(query, thread["combined_text"], model=effective_model)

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
                raw = await resp.json()
                parsed = _parse_decider_response(raw)
                return {
                    "success": True,
                    "root_id": thread["root_id"],
                    "elapsed_ms": elapsed,
                    "endpoint": url,
                    "model": effective_model,
                    "payload_sent": payload,
                    "raw_response": raw,
                    **parsed,
                }
            else:
                text = await resp.text()
                return {
                    "success": False,
                    "root_id": thread["root_id"],
                    "elapsed_ms": elapsed,
                    "endpoint": url,
                    "model": effective_model,
                    "payload_sent": payload,
                    "error": f"HTTP {resp.status}: {text[:200]}",
                    "is_relevant": False,
                    "verdict": "ERROR (PRUNED)",
                    "choice": "error",
                    "confidence": 0.0,
                    "reason": f"Decider HTTP error: {resp.status}",
                }
    except Exception as exc:
        return {
            "success": False,
            "root_id": thread["root_id"],
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
            "endpoint": url,
            "model": effective_model,
            "payload_sent": payload,
            "error": str(exc),
            "is_relevant": False,
            "verdict": "ERROR (PRUNED)",
            "choice": "error",
            "confidence": 0.0,
            "reason": f"Connection error: {exc}",
        }


async def prune_threads(
    session: aiohttp.ClientSession,
    query: str,
    threads: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    max_concurrency: int = 4,
) -> dict[str, Any]:
    """Evaluate all threads concurrently with the decider model."""
    t0 = time.time()
    effective_model = model or settings.decider_model
    sem = asyncio.Semaphore(max_concurrency)

    async def _bound(t: dict) -> dict:
        async with sem:
            return await _evaluate_thread(session, query, t, api_key=api_key, model=effective_model)

    decisions = await asyncio.gather(*[_bound(t) for t in threads])

    kept: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []
    for t, dec in zip(threads, decisions):
        entry = {"thread": t, "decision": dec}
        (kept if dec.get("is_relevant") else pruned).append(entry)

    return {
        "decisions": decisions,
        "kept_threads": kept,
        "pruned_threads": pruned,
        "kept_count": len(kept),
        "pruned_count": len(pruned),
        "total_evaluated": len(threads),
        "model": effective_model,
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
    }


# ── Step 5: Answer Generation (LLM / Chat Model) ─────────────────────────────

async def generate_answer(
    session: aiohttp.ClientSession,
    query: str,
    kept_threads: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    model_name: str | None = None,
    system_prompt: str | None = None,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """
    Generate comprehensive, talkative answer using configured chat model (/v1/chat/completions).
    Directs the model to provide an in-depth response with exact student references (#id)
    and quotes of what students said, without privacy/anonymity restrictions.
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
        "شما یک راهنمای صمیمی، دلسوز و باتجربه برای دانشجویان دانشگاه صنعتی قم (QUT) هستید؛ "
        "دقیقاً مانند یک دانشجوی سال‌بالایی باحال و آگاه که در تلگرام دارد به سوال هم‌دانشگاهیش پاسخ می‌دهد.\n\n"
        "الگوی ساختاری و لحن پاسخ (الزامی و بسیار مهم):\n"
        "۱. شروع با مقدمه صمیمی و محاوره‌ای (Conversational Introduction):\n"
        "   - پاسخ را با لحنی خودمانی، گرم و دوستانه (مثل «ببین...»، «راستش...») شروع کنید.\n"
        "   - در همان ابتدا، برداشت کلی از موضوع یا استاد را مطرح کنید و بلافاصله به عنوان نمونه به یکی از نظرات ملموس یا گفته‌های بچه‌ها اشاره کنید.\n"
        "   - الگوی لحن شروع (این صرفاً یک نمونه از سبک شروع است و نباید هاردکد شود؛ محتوا را کاملاً بر اساس پرسش کاربر و گفتگوهای ارسالی بنویسید):\n"
        "     «ببین [استاد/موضوع] خوبه ولی مثلاً یکی از بچه‌ها گفته که \"[نقل قول دقیق از پیام]\"...»\n"
        "۲. عدم تغییر و نقل وفادارانه پیام‌های مرجع (Do Not Change Reference Messages):\n"
        "   - پیام‌ها و گفته‌های دانشجویان را دست‌نخورده، دقیق و کاملاً وفادار به متن اصلی آرشیو نقل کنید. به هیچ وجه جملات و کلمات پیام‌های مرجع را تحریف نکنید یا تغییر ندهید.\n"
        "   - حریم خصوصی مطرح نیست؛ می‌توانید نام فرستنده پیام را ذکر کنید، یا بنویسید «یکی از بچه‌ها گفته:».\n"
        "۳. عدم ذکر شناسه عددی پیام‌ها (DO NOT Add IDs of References):\n"
        "   - به هیچ عنوان شماره، شناسه یا آیدی عددی پیام‌ها (مانند #1234 یا #شناسه) را در متن پاسخ نیاورید.\n"
        "۴. استفاده از پیام‌های غنی تلگرام (Telegram Rich Messages):\n"
        "   - برای هر نقل‌قول از پیام‌های دانشجویان، از فرمت نقل‌قول تلگرام (شروع هر خط نقل‌قول با علامت > ) استفاده کنید تا به شکل بلوک نقل‌قول شکیل (Blockquote) نمایش داده شود:\n"
        "     *علی گفته:* \n"
        "     > متن دقیق پیام دانشجو بدون تغییر\n"
        "   - از حروف‌چینی بولد (*متن بولد*) برای نام گوینده و تیترها استفاده کنید.\n"
        "۵. جمع‌بندی نهایی توسط مدل در انتهای پیام (Summary at the End):\n"
        "   - در انتهای پیام، حتماً یک جمع‌بندی مفید و تحلیل نهایی از دیدگاه خودتان تحت عنوان «📌 *جمع‌بندی:*» اضافه کنید و نتیجه‌گیری و توصیه‌های کلیدی را برای تصمیم‌گیری دانشجو ارائه دهید."
    )
    effective_system_prompt = system_prompt or default_system_prompt

    # Include up to 5 kept threads, allowing generous message text to capture full conversations
    context_blocks = []
    total_chars = 0
    max_context_chars = 12000

    for idx, item in enumerate(kept_threads[:5], 1):
        t = item["thread"]
        text_snippet = t["combined_text"]
        if len(text_snippet) > 2500:
            text_snippet = text_snippet[:2500] + "\n… [ادامه پیام‌های گفتگو کوتاه شد]"
        block = f"--- گفتگوی شماره {idx} (شناسه ریشه: #{t['root_id']}) ---\n{text_snippet}"
        if total_chars + len(block) > max_context_chars and idx > 1:
            break
        context_blocks.append(block)
        total_chars += len(block)

    context_str = "\n\n".join(context_blocks)

    user_prompt = (
        f"پرسش کاربر / دانشجو:\n{query}\n\n"
        f"════════════════════════════════════════════════════════════\n"
        f"پیام‌ها و گفتگوهای مرتبط استخراج‌شده از آرشیو دانشجویی QUT:\n"
        f"════════════════════════════════════════════════════════════\n"
        f"{context_str}\n\n"
        f"════════════════════════════════════════════════════════════\n"
        "دستور کار پاسخ‌گویی:\n"
        "۱. پیام را با یک مقدمه صمیمی، خودمانی و دانشجویی (الگویی شبیه: «ببین [موضوع/استاد] ... ولی مثلاً یکی از بچه‌ها گفته که \"...\"») آغاز کنید.\n"
        "۲. پیام‌های مرجع دانشجویان را دقیقاً، وفادارانه و بدون تغییر متن در قالب ریچ‌مسیج تلگرام (با شروع هر خط نقل‌قول با علامت > ) قرار دهید.\n"
        "۳. به هیچ وجه شناسه و شماره عددی پیام‌ها (#id) را در متن ننویسید.\n"
        "۴. در انتهای پیام، حتماً جمع‌بندی و نتیجه‌گیری نهایی خود را با عنوان 📌 *جمع‌بندی:* اضافه کنید."
    )

    effective_model = model_name or settings.chat_model
    if is_bedrock_converse:
        payload: dict[str, Any] = {
            "system": [{"text": effective_system_prompt}],
            "messages": [{"role": "user", "content": [{"text": user_prompt}]}],
            "inferenceConfig": {"maxTokens": 1500, "temperature": 0.7},
        }
    else:
        payload = {
            "model": effective_model,
            "messages": [
                {"role": "system", "content": effective_system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.7,
            "max_tokens": 1500,
        }

    def _extract_answer(data: dict[str, Any]) -> str | None:
        # Standard OpenAI Chat Completions format
        choices = data.get("choices", [])
        if choices and isinstance(choices, list) and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            if isinstance(msg, dict) and "content" in msg and msg["content"] is not None:
                return str(msg["content"]).strip()
        # AWS Bedrock Converse API format
        if "output" in data and isinstance(data["output"], dict):
            out_msg = data["output"].get("message")
            if isinstance(out_msg, dict):
                contents = out_msg.get("content", [])
                if contents and isinstance(contents, list) and isinstance(contents[0], dict):
                    if "text" in contents[0]:
                        return str(contents[0]["text"]).strip()
        # Anthropic direct API format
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
            else:
                text = await resp.text()
                logger.error("Chat model HTTP %d error from %s: %s", resp.status, url, text)

                # Retry with max_completion_tokens if OpenAI/Bedrock rejected max_tokens (common on reasoning models)
                if resp.status == 400 and not is_bedrock_converse and ("max_completion_tokens" in text or "max_tokens" in text):
                    alt_payload = dict(payload)
                    alt_payload.pop("max_tokens", None)
                    alt_payload["max_completion_tokens"] = 1500
                    if "temperature" in text:
                        alt_payload.pop("temperature", None)
                    logger.info("Retrying chat model with max_completion_tokens...")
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
                    if isinstance(err_json, dict):
                        inner = err_json.get("error")
                        if isinstance(inner, dict):
                            err_msg = inner.get("message")
                            err_code = inner.get("code")
                            if err_msg:
                                err_detail = f"{err_msg} (code: {err_code})" if err_code else err_msg
                        elif "message" in err_json:
                            err_detail = err_json["message"]
                except Exception:
                    pass

                if "Operation not allowed" in text:
                    region = "us-east-2"
                    if "bedrock-runtime." in url:
                        try:
                            region = url.split("bedrock-runtime.")[1].split(".")[0]
                        except Exception:
                            pass
                    err_detail = (
                        f"AWS Bedrock 'Operation not allowed'. Please verify: "
                        f"1) Model access is granted in AWS Bedrock Console under Model access (Region: {region}), "
                        f"2) Model ID matches your access (e.g. 'openai.gpt-5.4' vs 'us.openai.gpt-5.4'), and "
                        f"3) Your AWS account has Bedrock model invocation permissions."
                    )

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


# ── Full Pipeline ────────────────────────────────────────────────────────────

async def run_qa_pipeline(
    query: str,
    *,
    top_n: int | None = None,
    embed_api_key: str | None = None,
    decider_api_key: str | None = None,
    decider_model: str | None = None,
    chat_api_key: str | None = None,
    chat_model: str | None = None,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """
    Execute the full 5-step pipeline:
      1) Query Embedding via Diba-Embed (/v1/embeddings)
      2) Semantic Vector Search via PostgreSQL pgvector (ORDER BY m.embedding <=> $1::vector ASC LIMIT $2)
      3) Conversation Thread Reconstruction grouping by reply_root_id
      4) Decider & Pruning via Decider Model (/v1/systemone)
      5) Answer Generation / Text Generation via Chat Model (/v1/chat/completions)

    Returns dictionary containing hits, decisions, and the generated answer.
    """
    total_t0 = time.time()
    effective_top_n = top_n if top_n is not None else settings.top_n_results

    async with aiohttp.ClientSession() as session:
        # Step 1: Embed query
        step1 = await embed_query(session, query, api_key=embed_api_key)
        if not step1["success"]:
            return {
                "success": False,
                "error_step": 1,
                "error": step1.get("error", "خطای ناشناخته در embedding"),
                "step1_embedding": step1,
                "total_elapsed_ms": round((time.time() - total_t0) * 1000, 2),
            }

        # Step 2: Vector search with configurable top_n
        step2 = await search_vector_db(step1["embedding"], limit=effective_top_n)
        if step2["count"] == 0:
            return {
                "success": True,
                "query": query,
                "step1_embedding": step1,
                "step2_search": step2,
                "step3_threads": {"threads": [], "thread_count": 0, "elapsed_ms": 0},
                "step4_decider": {"kept_threads": [], "pruned_threads": [], "kept_count": 0, "pruned_count": 0, "elapsed_ms": 0},
                "step5_generation": {"success": True, "answer": "هیچ پیامی در آرشیو یافت نشد.", "elapsed_ms": 0},
                "answer": "هیچ پیامی در آرشیو یافت نشد.",
                "kept_threads": [],
                "pruned_threads": [],
                "final_kept_count": 0,
                "final_pruned_count": 0,
                "total_elapsed_ms": round((time.time() - total_t0) * 1000, 2),
            }

        # Step 3: Thread reconstruction
        step3 = await reconstruct_threads(step2["hits"])

        # Step 4: Decider pruning with /v1/systemone
        step4 = await prune_threads(session, query, step3["threads"], api_key=decider_api_key, model=decider_model)

        # Step 5: Answer generation using chat model
        if step4["kept_count"] > 0:
            step5 = await generate_answer(
                session,
                query,
                step4["kept_threads"],
                api_key=chat_api_key,
                model_name=chat_model,
                system_prompt=system_prompt,
                timeout_sec=180.0,
            )
            if not step5["success"]:
                # Graceful fallback: model unreachable but threads are available
                step5["answer"] = (
                    "گفتگوهای مرتبط در آرشیو یافت شدند، اما در برقراری ارتباط با مدل هوش مصنوعی برای تولید پاسخ مشکلی رخ داد. "
                    "لطفاً لحظاتی دیگر دوباره تلاش کنید."
                )
        else:
            step5 = {
                "success": True,
                "answer": "متأسفانه گفتگوی مفیدی درباره پرسش شما در آرشیو پیدا نشد.",
                "model": "none",
                "elapsed_ms": 0,
            }

    generation_error = step5.get("error") if not step5.get("success") else None

    return {
        "success": True,
        "query": query,
        "step1_embedding": step1,
        "step2_search": step2,
        "step3_threads": step3,
        "step4_decider": step4,
        "step5_generation": step5,
        "answer": step5.get("answer", ""),
        "kept_threads": step4["kept_threads"],
        "pruned_threads": step4["pruned_threads"],
        "final_kept_count": step4["kept_count"],
        "final_pruned_count": step4["pruned_count"],
        "generation_error": generation_error,
        "total_elapsed_ms": round((time.time() - total_t0) * 1000, 2),
    }
