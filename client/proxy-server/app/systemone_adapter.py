"""
Protocol adapter for decider endpoints (`/v1/systemone` and `/v1beta/decisions`) inside `llm-proxy`.

Allows clients to call `POST /v1/systemone` OR Google's Decisions API (`POST /v1beta/decisions`)
uniformly while `llm-proxy` routes with multi-key pooling, HTTP proxy rotation, and `ProxyLog`
auditing to any configured backend:
  1. Google Gemini Decisions API (`gemini-decision-1` / `gemini-decision-2` -> `/v1beta/decisions`)
  2. Native Mizan `/v1/systemone` (local or remote llama.cpp server)
  3. OpenAI Chat Completions (`/v1/chat/completions`) — Gemini, OpenRouter (including Jev), vLLM, Groq, etc.
  4. OpenJev native (`/api/openjev/decide`)
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Literal

UpstreamDeciderMode = Literal["native_systemone", "openjev", "gemini_decisions", "chat_completions"]

CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def _build_url(base_url: str, endpoint: str) -> str:
    base = base_url.strip().rstrip("/")
    ep = "/" + endpoint.lstrip("/")
    ep_no_v1 = ep[3:] if ep.startswith("/v1/") else ep
    if base.endswith(ep) or base.endswith(ep_no_v1):
        return base
    if base.endswith(("/v1", "/openai")) and ep.startswith("/v1/"):
        return f"{base}{ep_no_v1}"
    return f"{base}{ep}"


def _build_decisions_url(base_url: str) -> str:
    """Resolve Google `/v1beta/decisions` URL even if `base_url` ends with `/v1beta/openai` or `/v1`."""
    base = (base_url or "https://generativelanguage.googleapis.com").strip().rstrip("/")
    if base.endswith("/decisions"):
        return base
    if base.endswith("/openai"):
        base = base[: -len("/openai")].rstrip("/")
    if base.endswith("/v1beta"):
        return f"{base}/decisions"
    if base.endswith("/v1"):
        if "googleapis.com" in base.lower():
            return f"{base[:-3]}/v1beta/decisions"
        return f"{base}beta/decisions"
    return f"{base}/v1beta/decisions"


def detect_systemone_upstream_mode(section: Any) -> UpstreamDeciderMode:
    """
    Inspect `ProviderSection` (`base_url`, `model`, `name`) to pick the upstream wire format.
    Note: OpenRouter (`openrouter.ai`) uses OpenAI `chat_completions` even for `jev` models,
    whereas Google `gemini-decision-1` / `gemini-decision-2` uses `/v1beta/decisions`.
    """
    base = (getattr(section, "base_url", "") or "").lower()
    model = (getattr(section, "model", "") or "").lower()
    name = (getattr(section, "name", "") or "").lower()

    if "/decisions" in base or "gemini-decision" in model or "gemini-decision" in name:
        return "gemini_decisions"
    if "openjev" in base or "jev-ai.net" in base:
        return "openjev"
    if "/systemone" in base or "mizan" in model or "mizan" in name:
        return "native_systemone"
    return "chat_completions"


def _format_state_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        return "\n".join(f"{k}: {v}" for k, v in state.items())
    return json.dumps(state, ensure_ascii=False)


def _strip_json_fences(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    m = CODE_FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object in decider completion")
    return parsed


def _extract_raw_input(body: dict[str, Any]) -> Any:
    if "input" in body and body["input"] is not None:
        return body["input"]
    return body.get("state") or ""


def _build_chat_messages(body: dict[str, Any]) -> list[dict[str, str]]:
    state_text = _format_state_text(_extract_raw_input(body))
    questions = body.get("questions") or {}

    q_descriptions: list[str] = []
    for q_name, q_spec in questions.items():
        if not isinstance(q_spec, dict):
            continue
        q_type = str(q_spec.get("type") or "choice").lower()
        instr = str(q_spec.get("instructions") or "").strip()
        criteria = q_spec.get("criteria")
        if q_type == "noul":
            q_descriptions.append(
                f'- Question `{q_name}` (type="noul", yes/no probability in [0.0, 1.0]): {instr}'
            )
        elif isinstance(criteria, dict):
            crit_str = json.dumps(criteria, ensure_ascii=False)
            q_descriptions.append(
                f'- Question `{q_name}` (type="choice"): {instr}\n'
                f"  Allowed choice keys & meanings: {crit_str}"
            )
        elif isinstance(criteria, list):
            indexed = {i: c for i, c in enumerate(criteria)}
            crit_str = json.dumps(indexed, ensure_ascii=False)
            q_descriptions.append(
                f'- Question `{q_name}` (type="score", integer 0..{max(0, len(criteria) - 1)}): {instr}\n'
                f"  Scale: {crit_str}"
            )
        else:
            q_descriptions.append(f'- Question `{q_name}` (type="{q_type}"): {instr}')

    system_prompt = (
        "You are a strict, high-precision classification and relevance decider.\n"
        "Evaluate the given state against each question and its exact criteria.\n"
        "Return ONLY valid JSON of the form:\n"
        '{"answers": {"<question_name>": {"choice": "<exact allowed key or null>", '
        '"noul": <float 0.0..1.0 or null>, "score": <number or null>, '
        '"confidence": <float 0.0..1.0>, "reason": "<brief explanation>"}}}\n'
        "For `choice` questions, `choice` MUST be one of the exact allowed keys. "
        "For `noul` questions, set `noul` to P(yes) in [0.0, 1.0] and `choice` to \"yes\" or \"no\"."
    )
    user_prompt = (
        f"### State\n{state_text}\n\n"
        f"### Questions\n" + "\n".join(q_descriptions)
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _prepare_gemini_decisions_questions(questions: Any) -> dict[str, Any]:
    if not isinstance(questions, dict):
        return {}
    out: dict[str, Any] = {}
    for q_name, q_spec in questions.items():
        if not isinstance(q_spec, dict):
            continue
        spec_copy = copy.deepcopy(q_spec)
        q_type = str(spec_copy.get("type") or "choice").lower()
        # Normalize non-standard "options" key into "criteria" if present
        if "options" in spec_copy and "criteria" not in spec_copy:
            opts = spec_copy.pop("options")
            if isinstance(opts, list):
                spec_copy["criteria"] = {str(o): str(o) for o in opts}
            elif isinstance(opts, dict):
                spec_copy["criteria"] = opts
        if q_type == "choice" and not isinstance(spec_copy.get("criteria"), dict):
            spec_copy["type"] = "noul"
            spec_copy.pop("criteria", None)
        out[str(q_name)] = spec_copy
    return out


def prepare_upstream_systemone_request(
    section: Any,
    body: dict[str, Any],
    *,
    incoming_endpoint: str = "/v1/systemone",
) -> tuple[UpstreamDeciderMode, str, dict[str, Any]]:
    """Translate incoming `/v1/systemone` or `/v1beta/decisions` payload into target section's format."""
    mode = detect_systemone_upstream_mode(section)
    resolved_model = str(getattr(section, "model", "") or "").strip()
    base_url = str(getattr(section, "base_url", "") or "").strip()
    raw_input = _extract_raw_input(body)

    if mode == "gemini_decisions":
        target_url = _build_decisions_url(base_url)
        formatted_input: Any = (
            raw_input if isinstance(raw_input, (str, list)) else _format_state_text(raw_input)
        )
        forward_body = {
            "model": resolved_model or "gemini-decision-1",
            "input": formatted_input,
            "questions": _prepare_gemini_decisions_questions(body.get("questions")),
        }
        return mode, target_url, forward_body

    if mode == "native_systemone":
        target_url = _build_url(base_url, "/v1/systemone")
        forward_body = copy.deepcopy(body)
        if "state" not in forward_body or forward_body["state"] is None:
            forward_body["state"] = raw_input
        forward_body.pop("input", None)
        # Mizan expects "choice" with criteria rather than Gemini-native "noul"
        if isinstance(forward_body.get("questions"), dict):
            for q_spec in forward_body["questions"].values():
                if isinstance(q_spec, dict) and str(q_spec.get("type") or "").lower() == "noul":
                    q_spec["type"] = "choice"
                    q_spec.setdefault("criteria", {"yes": "Yes / True", "no": "No / False"})
        if resolved_model:
            forward_body["model"] = resolved_model
        return mode, target_url, forward_body

    if mode == "openjev":
        target_url = base_url.rstrip("/")
        if not target_url.endswith("/decide"):
            target_url = _build_url(base_url, "/api/openjev/decide")
        questions = body.get("questions") or {}
        q_spec = next((v for v in questions.values() if isinstance(v, dict)), {})
        q_type = str(q_spec.get("type") or "choice").lower()
        criteria = q_spec.get("criteria")
        if isinstance(criteria, dict):
            options = [str(v) for v in criteria.values()]
        elif isinstance(criteria, list):
            options = [str(v) for v in criteria]
        else:
            options = ["yes", "no"]

        forward_body = {
            "type": "score" if q_type == "score" else "choice",
            "state": _format_state_text(raw_input),
            "question": str(q_spec.get("instructions") or ""),
            "options": options,
        }
        return mode, target_url, forward_body

    # chat_completions (Gemini, OpenRouter, OpenAI, vLLM, Groq, etc.)
    target_url = _build_url(base_url, "/v1/chat/completions")
    forward_body = {
        "model": resolved_model,
        "messages": _build_chat_messages(body),
        "temperature": 0.0,
        "max_tokens": 384,
        "response_format": {"type": "json_object"},
    }
    return mode, target_url, forward_body


def _extract_chat_tokens(resp_json: Any) -> tuple[int | None, int | None]:
    if not isinstance(resp_json, dict):
        return None, None
    usage = resp_json.get("usage")
    if isinstance(usage, dict):
        return usage.get("prompt_tokens"), usage.get("completion_tokens")
    return None, None


def _normalize_single_answer(
    q_spec: dict[str, Any],
    raw_ans: dict[str, Any],
) -> dict[str, Any]:
    q_type = str(q_spec.get("type") or "choice").lower()
    criteria = q_spec.get("criteria")
    conf = raw_ans.get("confidence")
    try:
        conf_val = max(0.0, min(1.0, float(conf))) if conf is not None else 0.9
    except (TypeError, ValueError):
        conf_val = 0.9

    if q_type == "noul":
        noul_raw = raw_ans.get("noul")
        if noul_raw is not None:
            try:
                p_yes = max(0.0, min(1.0, float(noul_raw)))
            except (TypeError, ValueError):
                p_yes = 0.5
        else:
            raw_choice = str(raw_ans.get("choice") or "").strip().lower()
            p_yes = conf_val if raw_choice in ("yes", "true", "1", "بله", "relevant") else (1.0 - conf_val)
        c_val = round(max(p_yes, 1.0 - p_yes), 4)
        return {
            "noul": round(p_yes, 4),
            "choice": "yes" if p_yes >= 0.5 else "no",
            "confidence": c_val,
            "probabilities": {"yes": round(p_yes, 4), "no": round(1.0 - p_yes, 4)},
            "reason": str(raw_ans.get("reason") or ""),
        }

    if q_type == "choice" and isinstance(criteria, dict) and criteria:
        keys = [str(k) for k in criteria.keys()]
        raw_choice = str(raw_ans.get("choice") or "").strip().lower()
        matched_key = next((k for k in keys if k.lower() == raw_choice), "")
        if not matched_key:
            # Fuzzy fallback on boolean equivalents
            if raw_choice in ("true", "1", "relevant", "بله", "yes") and "yes" in keys:
                matched_key = "yes"
            elif raw_choice in ("false", "0", "irrelevant", "خیر", "no") and "no" in keys:
                matched_key = "no"
            elif keys:
                matched_key = keys[0]

        probs: dict[str, float] = {}
        if len(keys) == 2:
            other = keys[1] if keys[0] == matched_key else keys[0]
            probs = {matched_key: round(conf_val, 4), other: round(1.0 - conf_val, 4)}
        else:
            rem = round((1.0 - conf_val) / max(1, len(keys) - 1), 4)
            probs = {k: (round(conf_val, 4) if k == matched_key else rem) for k in keys}

        return {
            "choice": matched_key,
            "confidence": round(conf_val, 4),
            "probabilities": probs,
            "reason": str(raw_ans.get("reason") or ""),
        }

    # Score question
    score_val = raw_ans.get("score")
    try:
        s_num = float(score_val) if score_val is not None else 0.0
    except (TypeError, ValueError):
        s_num = 0.0
    return {
        "score": s_num,
        "confidence": round(conf_val, 4),
        "reason": str(raw_ans.get("reason") or ""),
    }


def normalize_upstream_systemone_response(
    mode: UpstreamDeciderMode,
    orig_body: dict[str, Any],
    resp_json: Any,
    *,
    incoming_endpoint: str = "/v1/systemone",
) -> tuple[dict[str, Any], int | None, int | None]:
    """Normalize upstream Gemini Decisions / Mizan / OpenJev / Chat Completions output."""
    if mode == "gemini_decisions":
        if not isinstance(resp_json, dict):
            return {"answers": {}}, None, None
        usage = resp_json.get("usage") or resp_json.get("usageMetadata") or {}
        prompt_t = None
        comp_t = None
        if isinstance(usage, dict):
            prompt_t = (
                usage.get("total_input_tokens")
                or usage.get("initial_input_tokens")
                or usage.get("promptTokenCount")
            )
            comp_t = usage.get("total_output_tokens", usage.get("candidatesTokenCount", 0))

        raw_ans_map = resp_json.get("answers")
        if not isinstance(raw_ans_map, dict):
            return resp_json, prompt_t, comp_t

        normalized_answers: dict[str, Any] = {}
        for q_name, ans in raw_ans_map.items():
            if not isinstance(ans, dict):
                normalized_answers[q_name] = ans
                continue
            item = dict(ans)
            if "noul" in item and "choice" not in item:
                try:
                    p_yes = max(0.0, min(1.0, float(item["noul"])))
                except (TypeError, ValueError):
                    p_yes = 0.5
                if incoming_endpoint != "/v1beta/decisions":
                    item["choice"] = "yes" if p_yes >= 0.5 else "no"
                    item["probabilities"] = {"yes": round(p_yes, 4), "no": round(1.0 - p_yes, 4)}
                if "confidence" not in item:
                    item["confidence"] = round(max(p_yes, 1.0 - p_yes), 4)
            elif isinstance(item.get("probabilities"), dict) and "confidence" not in item and item["probabilities"]:
                try:
                    item["confidence"] = round(max(float(v) for v in item["probabilities"].values()), 4)
                except (TypeError, ValueError):
                    pass
            normalized_answers[q_name] = item

        out = dict(resp_json)
        out["answers"] = normalized_answers
        return out, prompt_t, comp_t

    if mode == "native_systemone":
        if isinstance(resp_json, dict):
            return resp_json, None, None
        return {"answers": {}}, None, None

    questions = orig_body.get("questions") or {}

    if mode == "openjev":
        data = resp_json.get("data", resp_json) if isinstance(resp_json, dict) else {}
        if not isinstance(data, dict):
            data = {}
        answers: dict[str, Any] = {}
        for q_name, q_spec in questions.items():
            if not isinstance(q_spec, dict):
                continue
            criteria = q_spec.get("criteria")
            idx = data.get("decisionIndex")
            conf = float(data.get("confidence") or 0.9)
            raw_probs = data.get("probabilities")
            if isinstance(criteria, dict) and criteria:
                keys = list(criteria.keys())
                chosen_key = keys[int(idx)] if isinstance(idx, int) and 0 <= idx < len(keys) else keys[0]
                probs_map: dict[str, float] = {}
                if isinstance(raw_probs, list) and len(raw_probs) == len(keys):
                    probs_map = {str(k): round(float(p), 4) for k, p in zip(keys, raw_probs)}
                else:
                    probs_map = {str(chosen_key): round(conf, 4)}
                answers[q_name] = {
                    "choice": str(chosen_key),
                    "confidence": round(conf, 4),
                    "probabilities": probs_map,
                }
            else:
                answers[q_name] = {
                    "score": float(data.get("score") or 0.0),
                    "confidence": round(conf, 4),
                }
        return {"answers": answers}, None, None

    # chat_completions
    prompt_tokens, comp_tokens = _extract_chat_tokens(resp_json)
    content_raw = ""
    if isinstance(resp_json, dict):
        choices = resp_json.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict) and msg.get("content") is not None:
                content_raw = str(msg["content"])

    parsed = _strip_json_fences(content_raw) if content_raw else {}
    raw_answers = parsed.get("answers") if isinstance(parsed.get("answers"), dict) else None

    answers_out: dict[str, Any] = {}
    for q_name, q_spec in questions.items():
        if not isinstance(q_spec, dict):
            continue
        if raw_answers and isinstance(raw_answers.get(q_name), dict):
            q_raw = raw_answers[q_name]
        elif raw_answers and len(raw_answers) == 1:
            q_raw = next(iter(raw_answers.values()))
        else:
            q_raw = parsed
        answers_out[q_name] = _normalize_single_answer(q_spec, q_raw)

    return {"answers": answers_out}, prompt_tokens, comp_tokens
