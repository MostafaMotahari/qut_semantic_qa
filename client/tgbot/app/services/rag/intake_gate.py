"""
Stage 0B Pre-Pipeline Intake Gate.

Decides BEFORE running any expensive RAG steps (`CatalogIndex`, `EmbedClient`,
`QueryPlanner`, or PostgreSQL `datasets` SQL) whether a user's message:
  - `needs_rag`: seeks information about QUT university / professors / courses / campus / rules
                 or continues an active QUT conversation turn
  - `greeting`:  pure greeting, thanks, farewell, or bot chitchat
  - `spam`:      gibberish, character flood, empty noise, or promotional spam
  - `unrelated`: general question / chitchat unrelated to QUT archive

Non-`needs_rag` messages bypass the RAG pipeline completely and are answered directly
via the configured LLM. Fails open to `needs_rag` on uncertain or failed classification.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any, Literal

import aiohttp

from .persian_norm import normalize_lookup_key, normalize_persian_text
from .planner_schemas import PipelineConfig

logger = logging.getLogger(__name__)

IntakeIntent = Literal["needs_rag", "greeting", "spam", "unrelated"]

CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
URL_RE = re.compile(r"(?:https?://|t\.me/|bit\.ly/|www\.)", re.IGNORECASE)

_QUT_ACADEMIC_CUES_RE = re.compile(
    r"(?:دانشگاه|صنعتی|قم|qut|استاد|اساتید|دکتر|درس|دروس|واحد|انتخاب|حذف|اضافه|"
    r"امتحان|میان[\u200c\s]*ترم|پایان[\u200c\s]*ترم|نمره|ارفاق|حضور|غیاب|جزوه|"
    r"آزمایشگاه|\bآز\b|کارگاه|پروژه|سلف|خوابگاه|بوفه|سایت|گلستان|دانشکده|گروه|کلاس)",
    re.IGNORECASE,
)

# Standalone greeting / gratitude / small-talk vocabulary (normalized keys)
_PURE_GREETING_TOKENS: frozenset[str] = frozenset({
    "سلام", "علیکم", "درود", "صبح", "ظهر", "عصر", "شب", "بخیر", "خوش",
    "خوبی", "خوبید", "خوبین", "چطوری", "چطورید", "چطورین", "حالت", "حالتون",
    "چخبر", "چه", "خبر", "خبرا", "خسته", "نباشی", "نباشید", "نباشین",
    "مرسی", "ممنون", "ممنونم", "سپاس", "سپاسگزارم", "تشکر", "متشکر",
    "دستت", "درد", "نکنه", "موفق", "باشی", "باشید", "قربونت", "فدات",
    "خداحافظ", "بای", "فعلا", "اوکی", "باشه", "حله", "دمت", "گرم", "عالی",
    "داداش", "رفیق", "دوست", "عزیز", "گلم", "ربات", "بات", "باتی", "هوشمند",
    "جان", "آقا", "خانم", "تست", "hi", "hello", "hey", "helo", "salam",
    "thanks", "thank", "you", "bye", "ok", "okay", "test", "good", "morning",
    "night", "how", "are", "sup",
})

INTAKE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["intent", "confidence", "reason"],
    "properties": {
        "intent": {
            "type": "string",
            "enum": ["needs_rag", "greeting", "spam", "unrelated"],
        },
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
}

INTAKE_SYSTEM_PROMPT = """You are the strict Stage-0 Intake Gate for the QUT (دانشگاه صنعتی قم / Qom University of Technology) student QA assistant.

Your ONLY task: classify the latest user message into ONE of four intents BEFORE the RAG archive search runs:
1. `needs_rag`:
   - Any question or request asking for information about QUT university, professors, courses, exams, grading fairness, attendance, homework/projects, dorms, cafeteria, campus facilities, student organizations, registration/Golestan rules, or student experiences/recommendations.
   - ALSO `needs_rag` if the message mixes a greeting with a QUT question (e.g. "سلام خوبی؟ درباره دکتر فیروزی بگو").
   - ALSO `needs_rag` if the message is a follow-up referring to recent QUT conversation context (e.g. "امتحانش سخته؟", "اولی کدوم بود؟", "پس چرا؟").
2. `greeting`:
   - Pure greeting, polite small talk, gratitude, farewell, or asking how the bot is doing WITHOUT asking for any QUT information.
3. `spam`:
   - Nonsense/gibberish, character flooding, test noise, unsolicited ads, promotional/referral links, crypto/betting promos, or trolling flood.
4. `unrelated`:
   - Real questions or requests completely unrelated to QUT or student university life (e.g. general coding help, world trivia, weather, poems/jokes, cooking recipes, generic math like "2+2 چنده؟", translating a random sentence).

If you are unsure or the message might possibly ask about a professor, course, or university topic, choose `needs_rag`.
Return ONLY valid JSON matching the schema."""


@dataclass(slots=True)
class IntakeDecision:
    intent: IntakeIntent
    requires_pipeline: bool
    confidence: float
    source: str
    reason: str
    model: str | None = None
    elapsed_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "requires_pipeline": self.requires_pipeline,
            "confidence": self.confidence,
            "source": self.source,
            "reason": self.reason,
            "model": self.model,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
        }


def quick_intake_precheck(query: str) -> IntakeDecision | None:
    """
    Ultra-fast deterministic gate (~0.1ms) catching unmistakable pure greetings/thanks
    and gibberish/URL spam without calling any external API. Returns `None` when
    semantic judgment by LLM/Decider is needed.
    """
    t0 = time.monotonic()
    cleaned = normalize_persian_text(query)
    if not cleaned:
        return IntakeDecision(
            intent="spam",
            requires_pipeline=False,
            confidence=0.99,
            source="fast_regex",
            reason="Empty message.",
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    # Fewer than 2 alphanumeric/Persian characters (e.g. ".", "???", emoji-only)
    if not re.search(r"[a-zA-Z0-9\u0600-\u06FF]{2,}", cleaned):
        return IntakeDecision(
            intent="spam",
            requires_pipeline=False,
            confidence=0.97,
            source="fast_regex",
            reason="Symbols/punctuation only without substantive text.",
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    compact = re.sub(r"\s+", "", cleaned)
    if len(compact) >= 5 and len(set(compact)) <= 2:
        return IntakeDecision(
            intent="spam",
            requires_pipeline=False,
            confidence=0.97,
            source="fast_regex",
            reason="Repeated-character spam flood.",
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    # Promo / link spam containing URL without any university cues
    if URL_RE.search(cleaned) and not _QUT_ACADEMIC_CUES_RE.search(cleaned):
        return IntakeDecision(
            intent="spam",
            requires_pipeline=False,
            confidence=0.92,
            source="fast_regex",
            reason="External promotional link with no QUT context.",
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    # Pure greeting/chitchat tokens ONLY (never matches if any QUT/topic word appears)
    norm_key = normalize_lookup_key(cleaned)
    tokens = [t for t in norm_key.split(" ") if t]
    if 1 <= len(tokens) <= 7 and all(tok in _PURE_GREETING_TOKENS for tok in tokens):
        return IntakeDecision(
            intent="greeting",
            requires_pipeline=False,
            confidence=0.98,
            source="fast_regex",
            reason="Pure greeting / gratitude / small talk.",
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    return None


def _build_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        k = api_key.strip()
        headers["Authorization"] = k if k.startswith("Bearer ") else f"Bearer {k}"
        headers["X-API-Key"] = k.removeprefix("Bearer ").strip()
    return headers


def _resolve_chat_endpoint(raw_url: str) -> tuple[str, bool]:
    url = raw_url.strip().rstrip("/")
    is_bedrock_converse = "/converse" in url
    if not (url.endswith("/chat/completions") or is_bedrock_converse or url.endswith("/invoke")):
        if url.endswith(("/v1", "/openai")):
            url = f"{url}/chat/completions"
        else:
            url = f"{url}/v1/chat/completions"
    return url, is_bedrock_converse


def _resolve_chat_url(raw_url: str) -> str:
    return _resolve_chat_endpoint(raw_url)[0]


def _resolve_decider_url(raw_url: str) -> tuple[str, bool]:
    url = raw_url.strip().rstrip("/")
    if url.endswith("/decisions"):
        return url, True
    if url.endswith("/v1beta"):
        return f"{url}/decisions", True
    if url.endswith("/systemone") or url.endswith("/v1/systemone"):
        return url, False
    if url.endswith("/v1"):
        return f"{url}/systemone", False
    return f"{url}/v1/systemone", False


def _format_recent_history(history: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for turn in (history or [])[-3:]:
        item: dict[str, Any] = {
            "role": turn.get("role", "user"),
            "text": str(turn.get("text") or "")[:180],
        }
        ents = [
            str(e.get("canonical_name"))
            for e in (turn.get("resolved_entities") or [])
            if isinstance(e, dict) and e.get("canonical_name")
        ]
        if ents:
            item["resolved_entities"] = ents[:5]
        compact.append(item)
    return compact


def _strip_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    m = CODE_FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s != -1 and e > s:
            parsed = json.loads(cleaned[s : e + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from intake classifier")
    return parsed


def _choose_backend(config: PipelineConfig) -> tuple[str, str, str, str | None]:
    """Return `(wire_kind, url, model, api_key)` where `wire_kind` is `'decider'` or `'chat'`."""
    explicit_url = (config.intake_gate_url or "").strip()
    explicit_model = (config.intake_gate_model or "").strip()
    mode = (config.intake_gate_mode or "auto").strip().lower()
    api_key = config.intake_gate_api_key

    url_lower = explicit_url.lower()
    model_lower = explicit_model.lower()

    wants_decider = (
        mode == "decider"
        or (
            mode == "auto"
            and (
                "/systemone" in url_lower
                or "/decisions" in url_lower
                or "decision" in model_lower
                or "mizan" in model_lower
                or "jev" in model_lower
            )
        )
    )

    if wants_decider:
        raw_url = explicit_url or config.decider_url
        raw_model = explicit_model or config.decider_model or "general"
        eff_key = api_key if api_key is not None else config.decider_api_key
        return "decider", raw_url, raw_model, eff_key

    raw_url = explicit_url or config.planner_url or config.chat_url
    raw_model = explicit_model or config.planner_model or config.chat_model or "general"
    eff_key = api_key if api_key is not None else (config.planner_api_key or config.chat_api_key)
    return "chat", raw_url, raw_model, eff_key


async def _classify_via_decider(
    session: aiohttp.ClientSession,
    raw_url: str,
    model: str,
    api_key: str | None,
    user_payload: dict[str, Any],
    timeout_sec: float,
) -> tuple[IntakeIntent, float, str]:
    url, is_decisions = _resolve_decider_url(raw_url)
    headers = _build_headers(api_key)
    q_spec = {
        "type": "choice",
        "instructions": (
            "پیام کاربر را برای ربات پرسش‌وپاسخ دانشگاه صنعتی قم (QUT) دسته‌بندی کنید: "
            "اگر درباره اساتید، دروس، امتحانات، نمره، قوانین آموزشی، امکانات دانشگاه یا ادامه گفت‌وگوی قبلی است `needs_rag` بزنید؛ "
            "اگر صرفاً سلام/احوال‌پرسی/تشکر است `greeting`؛ "
            "اگر هرزنامه/حرف بی‌معنی/تبلیغ است `spam`؛ "
            "و اگر سؤال عمومی یا نامرتبط به دانشگاه است `unrelated` بزنید."
        ),
        "criteria": {
            "needs_rag": "نیاز به جستجو در داده‌ها و تجربیات دانشجویان دانشگاه صنعتی قم یا ادامه مکالمه درسی دارد.",
            "greeting": "فقط سلام، احوال‌پرسی، تشکر یا خداحافظی ساده است.",
            "spam": "هرزنامه، تبلیغ، لینک نامرتبط یا حروف بی‌معنی است.",
            "unrelated": "پرسش عمومی یا صحبتی است که ربطی به دانشگاه صنعتی قم ندارد.",
        },
    }
    state_str = json.dumps(user_payload, ensure_ascii=False)
    if is_decisions:
        payload: dict[str, Any] = {
            "model": model,
            "input": state_str,
            "questions": {"message_intent": q_spec},
        }
    else:
        payload = {
            "model": model,
            "state": user_payload,
            "questions": {"message_intent": q_spec},
        }

    async with session.post(
        url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=timeout_sec)
    ) as resp:
        text = await resp.text()
        if resp.status != 200:
            raise RuntimeError(f"Intake decider HTTP {resp.status}: {text[:220]}")
        data = json.loads(text)

    ans = (data.get("answers") or {}).get("message_intent") or {}
    raw_choice = str(ans.get("choice") or "needs_rag").strip().lower()
    if raw_choice not in ("needs_rag", "greeting", "spam", "unrelated"):
        raw_choice = "needs_rag"
    probs = ans.get("probabilities") or {}
    try:
        conf = float(probs.get(raw_choice, ans.get("confidence", 0.85)))
    except (TypeError, ValueError):
        conf = 0.85
    reason = str(ans.get("reason") or f"decider choice={raw_choice}")[:200]
    return raw_choice, max(0.0, min(1.0, conf)), reason  # type: ignore[return-value]


async def _classify_via_chat(
    session: aiohttp.ClientSession,
    raw_url: str,
    model: str,
    api_key: str | None,
    user_payload: dict[str, Any],
    timeout_sec: float,
) -> tuple[IntakeIntent, float, str]:
    url = _resolve_chat_url(raw_url)
    headers = _build_headers(api_key)
    base_body: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 180,
        "messages": [
            {"role": "system", "content": INTAKE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    }

    last_err: Exception | None = None
    for rf_mode in ("json_schema", "json_object"):
        body = dict(base_body)
        if rf_mode == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "qut_intake_classification",
                    "strict": True,
                    "schema": INTAKE_JSON_SCHEMA,
                },
            }
        else:
            body["response_format"] = {"type": "json_object"}

        try:
            async with session.post(
                url, json=body, headers=headers, timeout=aiohttp.ClientTimeout(total=timeout_sec)
            ) as resp:
                text = await resp.text()
                if resp.status == 200:
                    rjson = json.loads(text)
                    choices = rjson.get("choices") or []
                    msg = choices[0].get("message") if choices else {}
                    content = msg.get("content") if isinstance(msg, dict) else None
                    if not content:
                        raise ValueError("Empty content from intake LLM")
                    parsed = content if isinstance(content, dict) else _strip_json(str(content))
                    raw_intent = str(parsed.get("intent") or "needs_rag").strip().lower()
                    if raw_intent not in ("needs_rag", "greeting", "spam", "unrelated"):
                        raw_intent = "needs_rag"
                    try:
                        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.85))))
                    except (TypeError, ValueError):
                        conf = 0.85
                    reason = str(parsed.get("reason") or "")[:200]
                    return raw_intent, conf, reason  # type: ignore[return-value]

                if resp.status == 400 and rf_mode == "json_schema":
                    last_err = RuntimeError(f"HTTP 400 json_schema: {text[:200]}")
                    continue
                raise RuntimeError(f"Intake LLM HTTP {resp.status}: {text[:220]}")
        except Exception as exc:
            last_err = exc
            if rf_mode == "json_schema" and "400" in str(exc):
                continue
            break

    assert last_err is not None
    raise last_err


async def classify_message_intake(
    session: aiohttp.ClientSession,
    query: str,
    config: PipelineConfig,
    *,
    conversation_history: list[dict[str, Any]] | None = None,
) -> IntakeDecision:
    """
    Stage 0B Intake Gate: determines whether `query` needs the RAG pipeline (`needs_rag`)
    or should bypass processing cleanly via direct LLM (`greeting`, `spam`, `unrelated`).
    Fails open to `needs_rag` on error or low confidence.
    """
    t0 = time.monotonic()
    if not getattr(config, "enable_intake_gate", True):
        return IntakeDecision(
            intent="needs_rag",
            requires_pipeline=True,
            confidence=1.0,
            source="disabled",
            reason="Intake gate disabled in config.",
            elapsed_ms=0.0,
        )

    fast = quick_intake_precheck(query)
    if fast is not None:
        return fast

    wire_kind, raw_url, model, api_key = _choose_backend(config)
    user_payload = {
        "latest_user_message": normalize_persian_text(query),
        "recent_conversation": _format_recent_history(conversation_history),
    }

    try:
        if wire_kind == "decider":
            intent, conf, reason = await _classify_via_decider(
                session,
                raw_url,
                model,
                api_key,
                user_payload,
                timeout_sec=config.intake_gate_timeout_sec,
            )
            src = "intake_decider"
        else:
            intent, conf, reason = await _classify_via_chat(
                session,
                raw_url,
                model,
                api_key,
                user_payload,
                timeout_sec=config.intake_gate_timeout_sec,
            )
            src = "intake_llm"

        elapsed = round((time.monotonic() - t0) * 1000.0, 2)
        # Fail-open safety: bypass RAG ONLY when confident it's non-RAG
        if intent != "needs_rag" and conf < 0.70:
            return IntakeDecision(
                intent="needs_rag",
                requires_pipeline=True,
                confidence=conf,
                source=f"{src}_low_conf_fail_open",
                reason=f"Low non-RAG confidence ({conf:.2f}); routing safely to RAG. ({reason})",
                model=model,
                elapsed_ms=elapsed,
            )

        return IntakeDecision(
            intent=intent,
            requires_pipeline=(intent == "needs_rag"),
            confidence=round(conf, 4),
            source=src,
            reason=reason,
            model=model,
            elapsed_ms=elapsed,
        )
    except Exception as exc:
        elapsed = round((time.monotonic() - t0) * 1000.0, 2)
        return IntakeDecision(
            intent="needs_rag",
            requires_pipeline=True,
            confidence=0.5,
            source="fail_open",
            reason="Intake classifier unavailable; defaulting safely to RAG pipeline.",
            model=model,
            elapsed_ms=elapsed,
            error=str(exc)[:250],
        )


DIRECT_SYSTEM_PROMPT = (
    "شما دستیار صمیمی و دقیق دانشجویان دانشگاه صنعتی قم (QUT) هستید.\n"
    "پیام فعلی کاربر نیازی به جستجو در آرشیو تجربیات دانشجویان ندارد "
    "(سلام/احوال‌پرسی، هرزنامه، یا پرسش خارج از موضوع دانشگاه).\n"
    "قوانین پاسخ:\n"
    "۱. فارسی روان، محاوره‌ای محترمانه و کوتاه (حداکثر ۲ تا ۴ جمله) پاسخ دهید.\n"
    "۲. اگر پیام سلام، احوال‌پرسی یا تشکر است، گرم و کوتاه جواب دهید و یادآوری کنید که "
    "می‌توانید دربارهٔ اساتید، درس‌ها، امتحانات و امکانات دانشگاه صنعتی قم کمک کنید.\n"
    "۳. اگر پیام هرزنامه، بی‌معنی یا تبلیغ است، بدون تندی و بدون اجرای لینک/تبلیغ، کوتاه "
    "راهنمایی کنید که سؤال دانشگاهی بپرسند.\n"
    "۴. اگر پرسش عمومی و نامرتبط به دانشگاه است، یک پاسخ کوتاه و محترمانه بدهید و یادآوری کنید "
    "تمرکز اصلی شما روی پرسش‌های دانشجویی QUT است.\n"
    "۵. هرگز اطلاعات، نقل‌قول یا نام استاد/درس خیالی از دانشگاه صنعتی قم نسازید."
)


def fallback_direct_reply(intent: IntakeIntent | str) -> str:
    """Safe offline fallback text if direct Chat LLM generation fails."""
    if intent == "greeting":
        return (
            "سلام 👋 خوش اومدی! دربارهٔ اساتید، درس‌ها، امتحانات یا تجربه‌های بچه‌های "
            "دانشگاه صنعتی قم هر سؤالی داری بپرس."
        )
    if intent == "spam":
        return (
            "پیامت نامفهوم یا نامرتبط بود. اگر دربارهٔ اساتید، درس‌ها یا امکانات "
            "دانشگاه صنعتی قم سؤالی داری بپرس تا توی آرشیو برات بگردم."
        )
    return (
        "من دستیار ویژهٔ پرسش‌وپاسخ دانشجویان دانشگاه صنعتی قم (QUT) هستم و روی تجربیات "
        "دانشجویی، اساتید و درس‌ها تمرکز دارم. اگر دراین‌باره سؤالی داری خوشحال می‌شم کمکت کنم!"
    )


def _extract_chat_answer(data: dict[str, Any]) -> str | None:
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


async def post_chat_completion(
    session: aiohttp.ClientSession,
    *,
    chat_url: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str | None = None,
    temperature: float = 0.55,
    max_tokens: int = 1800,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Send an OpenAI-compatible or Bedrock-Converse chat completion request with 400 retry."""
    url, is_bedrock_converse = _resolve_chat_endpoint(chat_url)
    headers = _build_headers(api_key)

    if is_bedrock_converse:
        payload: dict[str, Any] = {
            "system": [{"text": system_prompt}],
            "messages": [{"role": "user", "content": [{"text": user_prompt}]}],
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
    else:
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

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
                answer_text = _extract_chat_answer(data)
                if answer_text is not None:
                    return {
                        "success": True,
                        "answer": answer_text,
                        "model": data.get("model", model_name),
                        "elapsed_ms": elapsed,
                    }
                return {
                    "success": False,
                    "error": f"Invalid response format: {data}",
                    "elapsed_ms": elapsed,
                }

            text = await resp.text()
            logger.error("Chat model HTTP %d error from %s: %s", resp.status, url, text[:500])
            if (
                resp.status == 400
                and not is_bedrock_converse
                and ("max_completion_tokens" in text or "max_tokens" in text)
            ):
                alt_payload = dict(payload)
                alt_payload.pop("max_tokens", None)
                alt_payload["max_completion_tokens"] = max_tokens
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
                        retry_answer = _extract_chat_answer(retry_data)
                        if retry_answer is not None:
                            return {
                                "success": True,
                                "answer": retry_answer,
                                "model": retry_data.get("model", model_name),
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


async def generate_direct_llm_reply(
    session: aiohttp.ClientSession,
    query: str,
    config: PipelineConfig,
    *,
    intent: IntakeIntent | str = "unrelated",
    conversation_history: list[dict[str, Any]] | None = None,
    system_prompt: str | None = None,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Generate a lightweight direct LLM reply for non-RAG messages without invoking retrieval."""
    history_lines: list[str] = []
    for turn in (conversation_history or [])[-4:]:
        role = str(turn.get("role") or "").lower()
        txt = str(turn.get("text") or turn.get("content") or "").strip()
        if role in ("user", "assistant") and txt:
            speaker = "کاربر" if role == "user" else "دستیار"
            history_lines.append(f"- {speaker}: {txt[:200]}")

    parts: list[str] = [f"دسته‌بندی ورودی: {intent}"]
    if history_lines:
        parts.append("زمینهٔ کوتاه گفت‌وگوی اخیر:\n" + "\n".join(history_lines))
    parts.append(f"پیام کاربر:\n{query}")

    return await post_chat_completion(
        session,
        chat_url=config.chat_url,
        model_name=config.chat_model,
        system_prompt=system_prompt or DIRECT_SYSTEM_PROMPT,
        user_prompt="\n\n".join(parts),
        api_key=config.chat_api_key,
        temperature=0.6,
        max_tokens=450,
        timeout_sec=timeout_sec,
    )
