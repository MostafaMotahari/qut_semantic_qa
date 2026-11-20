"""
Workflow pipeline for QUT Semantic QA:
1. Query Embedding (/v1/embeddings or /v1/embedding)
2. Semantic Search in PostgreSQL using pgvector (HNSW cosine distance)
3. Thread Reconstruction using reply_root_id
4. Decider & Pruning using /v1/systemone (with strict name matching)
"""

import asyncio
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from tortoise import Tortoise

DEFAULT_BASE_URL = os.getenv("COLAB_URL", "https://your-random-subdomain.trycloudflare.com")
DEFAULT_API_KEY = os.getenv("API_KEY", "")
DEFAULT_DECIDER_MODEL = os.getenv(
    "DECIDER_MODEL",
    os.getenv("DECIDER_MODEL_NAME", os.getenv("MIZAN_DECIDER_MODEL", os.getenv("MIZAN_MODEL", ""))),
)


def format_vector(vector: List[float]) -> str:
    """Format list of floats into pgvector string representation."""
    return "[" + ",".join(map(str, vector)) + "]"


def build_request_headers(api_key: Optional[str] = None) -> Dict[str, str]:
    """Construct HTTP headers including X-API-Key if provided."""
    headers = {"Content-Type": "application/json"}
    key = (api_key or DEFAULT_API_KEY or "").strip()
    if key:
        headers["X-API-Key"] = key
    return headers


async def fetch_query_embedding(
    session: aiohttp.ClientSession,
    query: str,
    base_url: str,
    api_key: Optional[str] = None,
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    """
    Fetch query embedding from the embedding endpoint.
    Attempts /v1/embeddings first, then /v1/embedding.
    Includes X-API-Key header when provided.
    """
    base = base_url.rstrip("/")
    endpoints = [f"{base}/v1/embeddings", f"{base}/v1/embedding"]
    headers = build_request_headers(api_key)

    payload = {
        "input": query,
        "input_type": "query",
        "normalize": True,
    }

    start_time = time.time()
    last_error = None

    for endpoint in endpoints:
        try:
            async with session.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout_sec),
            ) as resp:
                elapsed_ms = round((time.time() - start_time) * 1000, 2)
                if resp.status == 200:
                    data = await resp.json()
                    if (
                        isinstance(data, dict)
                        and "data" in data
                        and len(data["data"]) > 0
                        and "embedding" in data["data"][0]
                    ):
                        vec = data["data"][0]["embedding"]
                        return {
                            "success": True,
                            "endpoint_used": endpoint,
                            "embedding": vec,
                            "dimension": len(vec),
                            "preview": vec[:5] if len(vec) >= 5 else vec,
                            "elapsed_ms": elapsed_ms,
                            "raw": data,
                        }
                    else:
                        raise ValueError(f"Invalid embedding response format: {data}")
                elif resp.status == 404:
                    last_error = f"HTTP 404 on {endpoint}"
                    continue
                else:
                    text = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status} from {endpoint}: {text[:300]}")
        except Exception as e:
            last_error = str(e)
            if endpoint == endpoints[-1]:
                break

    return {
        "success": False,
        "error": f"Failed to fetch embedding: {last_error}",
        "elapsed_ms": round((time.time() - start_time) * 1000, 2),
    }


async def search_vector_db(
    embedding: List[float],
    limit: int = 5,
) -> Dict[str, Any]:
    """
    Search top-N messages in PostgreSQL ordered by cosine similarity.
    Uses pgvector HNSW index (<=> cosine distance).
    """
    start_time = time.time()
    conn = Tortoise.get_connection("default")
    vector_str = format_vector(embedding)

    query = """
        SELECT
            m.id,
            m.date,
            m.text,
            m.normalized_text,
            m.reply_to_message_id,
            m.reply_root_id,
            u.title AS sender_name,
            m.forwarded_from,
            1 - (m.embedding <=> $1::vector) AS similarity
        FROM message AS m
        LEFT JOIN "user" AS u ON u.id = m.user_id
        WHERE m.embedding IS NOT NULL
        ORDER BY m.embedding <=> $1::vector ASC
        LIMIT $2;
    """

    rows = await conn.execute_query_dict(query, [vector_str, limit])
    elapsed_ms = round((time.time() - start_time) * 1000, 2)

    hits = []
    for r in rows:
        sim = float(r.get("similarity") or 0.0)
        date_val = r.get("date")
        date_str = date_val.strftime("%Y-%m-%d %H:%M") if hasattr(date_val, "strftime") else str(date_val or "-")

        hits.append({
            "id": r["id"],
            "similarity": round(sim, 4),
            "date": date_str,
            "sender_name": r.get("sender_name") or r.get("forwarded_from") or "Anonymous",
            "reply_to_message_id": r.get("reply_to_message_id"),
            "reply_root_id": r.get("reply_root_id"),
            "text": (r.get("text") or r.get("normalized_text") or "").strip(),
            "normalized_text": (r.get("normalized_text") or "").strip(),
        })

    return {
        "hits": hits,
        "count": len(hits),
        "elapsed_ms": elapsed_ms,
    }


async def reconstruct_threads_for_hits(hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    For each message hit, determine its thread root (reply_root_id or id if standalone),
    group them, and retrieve the complete chronological conversation thread.
    """
    start_time = time.time()
    conn = Tortoise.get_connection("default")

    # Map root_id -> list of hit messages belonging to this thread
    roots_to_hits: Dict[int, List[Dict[str, Any]]] = {}

    for hit in hits:
        root_id = hit.get("reply_root_id") or hit["id"]
        if root_id not in roots_to_hits:
            roots_to_hits[root_id] = []
        roots_to_hits[root_id].append(hit)

    threads: List[Dict[str, Any]] = []

    for root_id, matched_hits in roots_to_hits.items():
        # Query full thread from PostgreSQL
        thread_query = """
            SELECT
                m.id,
                m.date,
                m.text,
                m.normalized_text,
                m.reply_to_message_id,
                m.reply_root_id,
                u.title AS sender_name,
                m.forwarded_from,
                m.like_reactions,
                m.dislike_reactions,
                m.heart_reactions
            FROM message AS m
            LEFT JOIN "user" AS u ON u.id = m.user_id
            WHERE m.reply_root_id = $1
            ORDER BY m.date ASC, m.id ASC;
        """
        rows = await conn.execute_query_dict(thread_query, [root_id])

        # If empty (e.g. standalone message where reply_root_id is null), query the single message
        if not rows:
            single_query = """
                SELECT
                    m.id,
                    m.date,
                    m.text,
                    m.normalized_text,
                    m.reply_to_message_id,
                    m.reply_root_id,
                    u.title AS sender_name,
                    m.forwarded_from,
                    m.like_reactions,
                    m.dislike_reactions,
                    m.heart_reactions
                FROM message AS m
                LEFT JOIN "user" AS u ON u.id = m.user_id
                WHERE m.id = $1;
            """
            rows = await conn.execute_query_dict(single_query, [root_id])

        matched_hit_ids = {h["id"] for h in matched_hits}
        best_similarity = max(h["similarity"] for h in matched_hits)

        messages_in_thread = []
        conversation_lines = []

        for row in rows:
            mid = row["id"]
            date_val = row.get("date")
            date_str = date_val.strftime("%Y-%m-%d %H:%M") if hasattr(date_val, "strftime") else str(date_val or "-")
            sender = row.get("sender_name") or row.get("forwarded_from") or f"User #{mid}"
            text = (row.get("text") or row.get("normalized_text") or "").strip()
            reply_to = row.get("reply_to_message_id")

            is_hit = mid in matched_hit_ids
            reply_tag = f" (in reply to #{reply_to})" if reply_to else ""

            messages_in_thread.append({
                "id": mid,
                "date": date_str,
                "sender": sender,
                "text": text,
                "reply_to": reply_to,
                "is_semantic_hit": is_hit,
                "like_reactions": row.get("like_reactions", 0),
                "dislike_reactions": row.get("dislike_reactions", 0),
                "heart_reactions": row.get("heart_reactions", 0),
            })

            line = f"[{sender} | #{mid}{reply_tag}]: {text}"
            conversation_lines.append(line)

        combined_text = "\n".join(conversation_lines)

        threads.append({
            "root_id": root_id,
            "message_count": len(messages_in_thread),
            "matched_hits": matched_hits,
            "matched_hit_ids": list(matched_hit_ids),
            "best_similarity": round(best_similarity, 4),
            "messages": messages_in_thread,
            "combined_text": combined_text,
        })

    # Sort threads by best semantic similarity descending
    threads.sort(key=lambda t: t["best_similarity"], reverse=True)
    elapsed_ms = round((time.time() - start_time) * 1000, 2)

    return {
        "threads": threads,
        "thread_count": len(threads),
        "elapsed_ms": elapsed_ms,
    }


def build_systemone_payload(
    query: str,
    conversation_text: str,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Construct /v1/systemone decider request payload.
    Emphasizes strict name verification and information relevance.
    """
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

    payload: Dict[str, Any] = {
        "state": {
            "user_query": query,
            "conversation": conversation_text,
        },
        "questions": {
            "relevance_decision": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }
    effective_model = model or (DEFAULT_DECIDER_MODEL if DEFAULT_DECIDER_MODEL else None)
    if effective_model:
        payload["model"] = effective_model
    return payload


def parse_systemone_response(resp_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse decider response from /v1/systemone.
    Supports choice ('yes'/'no', 'relevant'/'irrelevant'), score, and probabilities.
    """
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
            # Pick first dict value if available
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
        reason = "Matched query and name precisely; contains useful info."
    elif choice in ("no", "irrelevant", "false", "0"):
        is_relevant = False
        confidence = float(probs.get(choice, probs.get("no", 0.9))) if probs else 0.9
        reason = "Pruned: Did not match the target entity/name or lacked useful information."
    elif score is not None:
        try:
            s_val = float(score)
            is_relevant = s_val >= 0.5
            confidence = s_val if is_relevant else (1.0 - s_val)
            reason = f"Decision based on score {s_val:.2f}"
        except (ValueError, TypeError):
            is_relevant = False
    elif probs and isinstance(probs, dict):
        p_yes = float(probs.get("yes", probs.get("relevant", 0.0)))
        p_no = float(probs.get("no", probs.get("irrelevant", 0.0)))
        is_relevant = p_yes > p_no
        confidence = max(p_yes, p_no)
        reason = f"Probability choice: yes={p_yes:.2f}, no={p_no:.2f}"
    else:
        # Fallback if structure is unknown
        is_relevant = False
        confidence = 0.0
        reason = "Unknown response format from decider model."

    return {
        "is_relevant": is_relevant,
        "verdict": "KEPT" if is_relevant else "PRUNED",
        "choice": choice or ("yes" if is_relevant else "no"),
        "confidence": round(confidence, 3),
        "reason": reason,
        "probabilities": probs,
        "q_data": q_data,
    }


async def evaluate_single_thread(
    session: aiohttp.ClientSession,
    query: str,
    thread: Dict[str, Any],
    base_url: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    """Send one conversation thread to /v1/systemone decider model with X-API-Key."""
    endpoint = f"{base_url.rstrip('/')}/v1/systemone"
    headers = build_request_headers(api_key)
    effective_model = model or (DEFAULT_DECIDER_MODEL if DEFAULT_DECIDER_MODEL else None)
    payload = build_systemone_payload(query, thread["combined_text"], model=effective_model)

    start_time = time.time()
    try:
        async with session.post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=timeout_sec),
        ) as resp:
            elapsed_ms = round((time.time() - start_time) * 1000, 2)
            if resp.status == 200:
                raw_json = await resp.json()
                parsed = parse_systemone_response(raw_json)
                return {
                    "success": True,
                    "root_id": thread["root_id"],
                    "elapsed_ms": elapsed_ms,
                    "endpoint": endpoint,
                    "model": effective_model,
                    "payload_sent": payload,
                    "raw_response": raw_json,
                    **parsed,
                }
            else:
                text = await resp.text()
                return {
                    "success": False,
                    "root_id": thread["root_id"],
                    "elapsed_ms": elapsed_ms,
                    "endpoint": endpoint,
                    "model": effective_model,
                    "payload_sent": payload,
                    "error": f"HTTP {resp.status}: {text[:200]}",
                    "is_relevant": False,
                    "verdict": "ERROR (PRUNED)",
                    "choice": "error",
                    "confidence": 0.0,
                    "reason": f"Decider HTTP error: {resp.status}",
                }
    except Exception as e:
        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        return {
            "success": False,
            "root_id": thread["root_id"],
            "elapsed_ms": elapsed_ms,
            "endpoint": endpoint,
            "model": effective_model,
            "payload_sent": payload,
            "error": str(e),
            "is_relevant": False,
            "verdict": "ERROR (PRUNED)",
            "choice": "error",
            "confidence": 0.0,
            "reason": f"Connection error: {e}",
        }


async def prune_threads_with_decider(
    session: aiohttp.ClientSession,
    query: str,
    threads: List[Dict[str, Any]],
    base_url: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_concurrency: int = 4,
) -> Dict[str, Any]:
    """
    Evaluate all conversation threads concurrently using /v1/systemone decider.
    """
    start_time = time.time()
    sem = asyncio.Semaphore(max_concurrency)
    effective_model = model or (DEFAULT_DECIDER_MODEL if DEFAULT_DECIDER_MODEL else None)

    async def _bound_eval(t):
        async with sem:
            return await evaluate_single_thread(session, query, t, base_url, api_key=api_key, model=effective_model)

    decisions = await asyncio.gather(*[_bound_eval(t) for t in threads])
    elapsed_ms = round((time.time() - start_time) * 1000, 2)

    kept_threads = []
    pruned_threads = []

    for t, dec in zip(threads, decisions):
        combined_entry = {
            "thread": t,
            "decision": dec,
        }
        if dec.get("is_relevant", False):
            kept_threads.append(combined_entry)
        else:
            pruned_threads.append(combined_entry)

    return {
        "decisions": decisions,
        "kept_threads": kept_threads,
        "pruned_threads": pruned_threads,
        "kept_count": len(kept_threads),
        "pruned_count": len(pruned_threads),
        "total_evaluated": len(threads),
        "model": effective_model,
        "elapsed_ms": elapsed_ms,
    }


async def run_complete_workflow(
    query: str,
    base_url: str,
    top_n: int = 5,
    api_key: Optional[str] = None,
    decider_model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Full end-to-end execution of the QUT Semantic QA workflow:
    1. Query Embedding (with X-API-Key)
    2. Vector Search (PostgreSQL pgvector)
    3. Conversation Thread Reconstruction (reply_root_id)
    4. Decider & Pruning (/v1/systemone with X-API-Key)
    """
    total_start = time.time()

    async with aiohttp.ClientSession() as session:
        # Step 1: Query Embedding
        step1 = await fetch_query_embedding(session, query, base_url, api_key=api_key)
        if not step1["success"]:
            return {
                "success": False,
                "error_step": 1,
                "error": step1.get("error", "Unknown embedding failure"),
                "step1_embedding": step1,
                "total_elapsed_ms": round((time.time() - total_start) * 1000, 2),
            }

        # Step 2: Semantic Vector Search
        step2 = await search_vector_db(step1["embedding"], limit=top_n)

        if step2["count"] == 0:
            return {
                "success": True,
                "query": query,
                "base_url": base_url,
                "step1_embedding": step1,
                "step2_search": step2,
                "step3_threads": {"threads": [], "thread_count": 0, "elapsed_ms": 0},
                "step4_decider": {"kept_threads": [], "pruned_threads": [], "kept_count": 0, "pruned_count": 0, "elapsed_ms": 0},
                "final_kept_count": 0,
                "total_elapsed_ms": round((time.time() - total_start) * 1000, 2),
            }

        # Step 3: Thread Reconstruction
        step3 = await reconstruct_threads_for_hits(step2["hits"])

        # Step 4: Decider / Pruning Model
        step4 = await prune_threads_with_decider(session, query, step3["threads"], base_url, api_key=api_key, model=decider_model)

    total_elapsed_ms = round((time.time() - total_start) * 1000, 2)

    return {
        "success": True,
        "query": query,
        "base_url": base_url,
        "step1_embedding": step1,
        "step2_search": step2,
        "step3_threads": step3,
        "step4_decider": step4,
        "final_kept_count": step4["kept_count"],
        "final_pruned_count": step4["pruned_count"],
        "total_elapsed_ms": total_elapsed_ms,
    }
