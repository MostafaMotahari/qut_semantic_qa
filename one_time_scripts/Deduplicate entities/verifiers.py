"""
Stage 3 Verification & Cluster Pruning clients for Entity Deduplication:
  - `LLMClusterVerifier`: Structured sub-clustering via `/v1/chat/completions` (Gemini, etc.)
  - `DeciderPruner`: Calibrated binary/choice pruning & confirmation via `llm-proxy`
    (`/v1/systemone` or `/v1beta/decisions`) supporting Google `gemini-decision-1`,
    `gemini-decision-2`, OpenRouter `jev`, OpenJev, and native Mizan.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import re
from typing import Any

import aiohttp

from persian_entity_norm import (
    entity_type_priority,
    normalize_entity_type,
    normalize_persian_text,
)

CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


@dataclass(slots=True)
class EntityNode:
    """Entity record (or collapsed Tier-1 group) evaluated during clustering & verification."""

    id: int
    canonical_name: str
    entity_type: str | None
    description: str | None
    claim_count: int
    claim_ids: frozenset[int] = field(default_factory=frozenset)
    sample_claims: list[str] = field(default_factory=list)
    member_ids: list[int] = field(default_factory=list)
    member_snapshots: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.member_ids:
            self.member_ids = [self.id]


@dataclass(slots=True)
class MergeCluster:
    """Verified cluster ready to merge into one winning `ConversationEntity`."""

    member_nodes: list[EntityNode]
    winner_node: EntityNode
    canonical_name: str
    entity_type: str | None
    merged_description: str | None
    confidence: float
    source: str
    reason: str
    pruned_notes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def all_entity_ids(self) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for n in self.member_nodes:
            for mid in n.member_ids:
                if mid not in seen:
                    seen.add(mid)
                    out.append(mid)
        return out

    @property
    def loser_entity_ids(self) -> list[int]:
        wid = self.winner_node.id
        return [eid for eid in self.all_entity_ids if eid != wid]


def select_winner_node(nodes: list[EntityNode]) -> tuple[EntityNode, str, str | None, str | None]:
    """
    Elect the cluster winner strictly by **higher count of claims** (`claim_count`),
    breaking exact ties by specific domain `entity_type` > fuller name > lowest `id`.
    """
    ordered = sorted(
        nodes,
        key=lambda n: (
            -int(n.claim_count),
            -entity_type_priority(n.entity_type),
            -len(normalize_persian_text(n.canonical_name)),
            int(n.id),
        ),
    )
    winner = ordered[0]
    chosen_name = normalize_persian_text(winner.canonical_name) or winner.canonical_name

    # Keep winner's entity_type unless generic ('other'/None) and another member has concrete domain type
    chosen_type = normalize_entity_type(winner.entity_type)
    if chosen_type in ("other", None):
        for n in ordered:
            nt = normalize_entity_type(n.entity_type)
            if nt not in ("other", None):
                chosen_type = nt
                break

    # Pick richest non-empty description (preferring winner's when substantive)
    chosen_desc = (winner.description or "").strip() or None
    if not chosen_desc or len(chosen_desc) < 12:
        for n in ordered:
            cand_d = (n.description or "").strip()
            if cand_d and (not chosen_desc or len(cand_d) > len(chosen_desc)):
                chosen_desc = cand_d

    return winner, chosen_name, chosen_type, chosen_desc


def _strip_and_parse_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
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
        raise ValueError("Expected JSON object from LLM verifier")
    return parsed


def _build_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        k = api_key.strip()
        headers["Authorization"] = k if k.startswith("Bearer ") else f"Bearer {k}"
        headers["X-API-Key"] = k.removeprefix("Bearer ").strip()
    return headers


def _resolve_chat_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith(("/v1", "/openai")):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _resolve_decider_url(raw_url: str) -> tuple[str, bool]:
    """Return `(resolved_url, is_native_decisions_endpoint)`."""
    url = raw_url.strip().rstrip("/")
    if url.endswith("/decisions"):
        return url, True
    if url.endswith("/v1beta") or url.endswith("/v1beta/decisions"):
        return (url if url.endswith("/decisions") else f"{url}/decisions"), True
    if url.endswith("/systemone") or url.endswith("/v1/systemone"):
        return url, False
    if url.endswith("/v1"):
        return f"{url}/systemone", False
    return f"{url}/v1/systemone", False


CLUSTER_VERIFIER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["merge_groups", "notes"],
    "properties": {
        "merge_groups": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["member_ids", "confidence", "reason"],
                "properties": {
                    "member_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
            },
        },
        "notes": {"type": "string"},
    },
}

CLUSTER_VERIFIER_SYSTEM_PROMPT = """You are a strict Persian Knowledge-Graph Entity Deduplication Adjudicator for QUT (دانشگاه صنعتی قم / Qom University of Technology).

You will receive a candidate block of 2..15 entities extracted from student Telegram chats, including each entity's `id`, `canonical_name`, `entity_type`, `description`, `claim_count`, `sample_claims`, and `cooccurring_pairs` (how often two candidates appear together on the SAME claim).

Your job: return ONLY subgroups of `member_ids` (>= 2 IDs) that **definitely refer to the exact same single real-world person, course, facility, or concept** with high certainty. Leave unrelated, ambiguous, or distinct entities ungrouped (do NOT force merges).

### Strict Domain Rules:
1. **Professors / People (MERGE when clearly the same person):**
   - Example: `خانم فرنام`, `دکتر فرنام`, `استاد فرنام`, `فرنام` -> if the attached claims refer to the same professor/instructor, put all matching IDs into one `member_ids` group with `confidence >= 0.92`.
   - **NEVER MERGE** different gender titles (`آقای X` vs `خانم X`).
   - **NEVER MERGE** two distinct full names sharing a surname (`دکتر علی محمدی` vs `دکتر رضا محمدی`).
   - **DO NOT MERGE** an ambiguous bare surname entity (e.g. `دکتر محمدی`) if claims inside it mix two different first names/departments or if you are not confident which person it is.
2. **Courses vs Professors vs Labs (CRITICAL ANTI-CORRUPTION):**
   - **NEVER MERGE** a course entity with a professor entity (e.g. keep `معادلات فرنام` (course) separate from `دکتر فرنام` (professor)!).
   - **NEVER MERGE** `آزمایشگاه فیزیک ۱` or `کارگاه ...` with `فیزیک ۱` — labs/workshops are separate entities!
   - **NEVER MERGE** distinct course numbers (`ریاضی ۱` vs `ریاضی ۲`).
   - High co-occurrence on the same claims (`cooccurring_pairs`) usually means two DISTINCT entities mentioned in the same sentence (e.g. course + professor), NOT duplicates — unless the claims explicitly use them interchangeably as typos/aliases.
3. **Facilities / Organizations / Spelling Variants:**
   - **NEVER MERGE** `سایت برق`, `دانشکده برق`, and `گروه برق`.
   - **DO MERGE** true Persian/Arabic character variants, typo variants, English/Persian equivalents of the exact same concept (`فزیک ۱` + `فیزیک یک`, `گلستان` + `golestan`), and same entity split across `(X, other)` + `(X, professor/course)`.

Return valid JSON matching the schema (`merge_groups`: list of verified groups with >= 2 IDs each, or `[]` if nothing in this block should merge)."""


class LLMClusterVerifier:
    """Structured LLM verifier using OpenAI-compatible `/v1/chat/completions` (e.g. via `llm-proxy`)."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        endpoint_url: str,
        *,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        timeout_sec: float = 45.0,
        concurrency: int = 4,
    ) -> None:
        self.session = session
        self.url = _resolve_chat_url(endpoint_url)
        self.model = model
        self.headers = _build_headers(api_key)
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.calls = 0
        self.succeeded = 0
        self.errors = 0
        self.not_found_count = 0
        self.error_samples: list[str] = []

    def _record_error(self, msg: str, *, is_404: bool = False) -> None:
        self.errors += 1
        if is_404:
            self.not_found_count += 1
        if len(self.error_samples) < 5:
            self.error_samples.append(msg)
        if self.errors <= 3:
            print(f"[ERROR][LLMClusterVerifier] {msg}", flush=True)

    async def verify_block(
        self,
        block_nodes: list[EntityNode],
        *,
        block_reasons: list[str],
    ) -> list[tuple[list[EntityNode], float, str]]:
        """Backward-compatible wrapper returning only verified sub-clusters."""
        results, _failed = await self.verify_block_with_status(
            block_nodes, block_reasons=block_reasons
        )
        return results

    async def verify_block_with_status(
        self,
        block_nodes: list[EntityNode],
        *,
        block_reasons: list[str],
    ) -> tuple[list[tuple[list[EntityNode], float, str]], bool]:
        """
        Evaluate one candidate block of `EntityNode`s and return:
        `(verified_sub_clusters, request_failed)`.
        Distinguishing transport/HTTP failure from intentional `merge_groups=[]` allows
        clean fallback to `DeciderPruner` instead of silently marking blocks `keep_separate`.
        """
        if len(block_nodes) < 2:
            return [], False

        node_by_id = {n.id: n for n in block_nodes}
        co_pairs: list[dict[str, Any]] = []
        for i in range(len(block_nodes)):
            for j in range(i + 1, len(block_nodes)):
                a, b = block_nodes[i], block_nodes[j]
                if a.claim_ids and b.claim_ids:
                    shared = len(a.claim_ids & b.claim_ids)
                    if shared > 0:
                        co_pairs.append({"id_a": a.id, "id_b": b.id, "shared_claims": shared})

        user_payload = {
            "blocking_signals": block_reasons[:6],
            "cooccurring_pairs": co_pairs[:20],
            "candidates": [
                {
                    "id": n.id,
                    "canonical_name": n.canonical_name,
                    "entity_type": n.entity_type,
                    "description": (n.description or "")[:220],
                    "claim_count": n.claim_count,
                    "sample_claims": [c[:240] for c in n.sample_claims[:3]],
                }
                for n in sorted(block_nodes, key=lambda x: (-x.claim_count, x.id))
            ],
        }

        base_body: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 1200,
            "messages": [
                {"role": "system", "content": CLUSTER_VERIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }

        raw_parsed: dict[str, Any] | None = None
        last_err: str | None = None
        last_is_404 = False
        self.calls += 1

        async with self.semaphore:
            for rf_mode in ("json_schema", "json_object"):
                body = dict(base_body)
                if rf_mode == "json_schema":
                    body["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "entity_merge_verification",
                            "strict": True,
                            "schema": CLUSTER_VERIFIER_JSON_SCHEMA,
                        },
                    }
                else:
                    body["response_format"] = {"type": "json_object"}

                for attempt in range(1, 3):
                    try:
                        async with self.session.post(
                            self.url, json=body, headers=self.headers, timeout=self.timeout
                        ) as resp:
                            text = await resp.text()
                            if resp.status == 200:
                                rjson = json.loads(text)
                                choices = rjson.get("choices") or []
                                msg = choices[0].get("message") if choices else {}
                                content = msg.get("content") if isinstance(msg, dict) else None
                                if content:
                                    raw_parsed = (
                                        content
                                        if isinstance(content, dict)
                                        else _strip_and_parse_json(str(content))
                                    )
                                    last_err = None
                                else:
                                    last_err = "Empty completion content from LLM"
                                break
                            if resp.status == 400 and rf_mode == "json_schema":
                                last_err = f"HTTP 400 (json_schema): {text[:200]}"
                                break
                            if resp.status in (429, 502, 503, 504) and attempt < 2:
                                retry_after = resp.headers.get("Retry-After")
                                delay = min(15.0, float(retry_after)) if retry_after and retry_after.replace(".", "", 1).isdigit() else 2.0
                                await asyncio.sleep(delay)
                                continue
                            last_is_404 = resp.status == 404
                            last_err = f"HTTP {resp.status} from {self.url} (model={self.model}): {text[:220]}"
                            break
                    except Exception as exc:
                        last_err = f"{type(exc).__name__} on {self.url}: {exc}"
                        if attempt < 2:
                            await asyncio.sleep(1.0)
                            continue
                        break

                if raw_parsed is not None:
                    break
                if last_err and "json_schema" in last_err:
                    continue
                break

        if raw_parsed is None:
            self._record_error(last_err or "LLM returned empty response", is_404=last_is_404)
            return [], True

        self.succeeded += 1
        results: list[tuple[list[EntityNode], float, str]] = []
        used_ids: set[int] = set()
        for grp in raw_parsed.get("merge_groups") or []:
            if not isinstance(grp, dict):
                continue
            raw_ids = grp.get("member_ids") or []
            sub_nodes: list[EntityNode] = []
            for raw_id in raw_ids:
                try:
                    eid = int(raw_id)
                except (TypeError, ValueError):
                    continue
                if eid in node_by_id and eid not in used_ids:
                    used_ids.add(eid)
                    sub_nodes.append(node_by_id[eid])
            if len(sub_nodes) < 2:
                continue
            try:
                conf = max(0.0, min(1.0, float(grp.get("confidence", 0.0))))
            except (TypeError, ValueError):
                conf = 0.0
            reason = str(grp.get("reason") or raw_parsed.get("notes") or "").strip()[:300]
            results.append((sub_nodes, conf, reason))

        return results, False


class DeciderPruner:
    """
    Universal Decider verifier & cluster pruner routing through `llm-proxy`:
      - `/v1/systemone` (Mizan, OpenRouter Jev, OpenJev, Gemini Decision 1/2, or Chat Fallback)
      - `/v1beta/decisions` (Google Gemini Decision 1 / Decision 2 directly via proxy)
    """

    def __init__(
        self,
        session: aiohttp.ClientSession,
        endpoint_url: str,
        *,
        model: str = "gemini-decision-1",
        api_key: str | None = None,
        question_type: str = "choice",  # "choice" | "noul"
        timeout_sec: float = 25.0,
        concurrency: int = 6,
    ) -> None:
        self.session = session
        self.url, self.is_native_decisions = _resolve_decider_url(endpoint_url)
        self.model = model
        self.headers = _build_headers(api_key)
        self.question_type = question_type.strip().lower() if question_type else "choice"
        if self.question_type not in ("choice", "noul"):
            self.question_type = "choice"
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.calls = 0
        self.succeeded = 0
        self.errors = 0
        self.error_samples: list[str] = []

    def _record_error(self, msg: str) -> None:
        self.errors += 1
        if len(self.error_samples) < 5:
            self.error_samples.append(msg)
        if self.errors <= 3:
            print(f"[ERROR][DeciderPruner] {msg}", flush=True)

    @staticmethod
    def _format_entity_summary(node: EntityNode) -> str:
        parts = [f"نام: {node.canonical_name} | نوع: {node.entity_type or 'نامشخص'} | تعداد ادعا: {node.claim_count}"]
        if node.description:
            parts.append(f"توضیح: {node.description[:180]}")
        for idx, c in enumerate(node.sample_claims[:2], 1):
            parts.append(f"ادعای نمونه {idx}: {c[:180]}")
        return "\n  ".join(parts)

    async def decide_same_entity(
        self,
        anchor: EntityNode,
        candidate: EntityNode,
    ) -> tuple[bool, float, str]:
        """
        Ask the decider model whether `anchor` and `candidate` refer to the exact same
        single real-world entity. Returns `(is_same, prob_yes, detail)`.
        """
        shared_claims = len(anchor.claim_ids & candidate.claim_ids) if (anchor.claim_ids and candidate.claim_ids) else 0
        state_str = (
            f"موجودیت A (اصلی):\n  {self._format_entity_summary(anchor)}\n\n"
            f"موجودیت B (کاندید ادغام):\n  {self._format_entity_summary(candidate)}\n\n"
            f"تعداد ادعاهای مشترک (هم‌رخداد در یک جمله): {shared_claims}"
        )

        instructions = (
            "آیا موجودیت A و موجودیت B قطعاً و با اطمینان بالا به یک شخص، درس، مکان یا موجودیت یکسان "
            "در دانشگاه صنعتی قم اشاره دارند (مثلاً دکتر فرنام و خانم فرنام و فرنام)؟ "
            "اگر ممکن است دو فرد متفاوت باشند (مثل علی محمدی و رضا محمدی، یا آقا و خانم)، "
            "یا یکی درس و دیگری استاد باشد (مثل معادلات فرنام و دکتر فرنام)، "
            "یا آزمایشگاه/سایت با درس/دانشکده متفاوت باشد، حتماً no انتخاب کنید."
        )

        q_spec: dict[str, Any] = {"type": self.question_type, "instructions": instructions}
        if self.question_type == "choice":
            q_spec["criteria"] = {
                "yes": "هر دو قطعاً به یک موجودیت واحد اشاره دارند و ادغامشان کاملاً امن است.",
                "no": "متفاوت یا مبهم هستند و نباید ادغام شوند.",
            }

        if self.is_native_decisions:
            payload: dict[str, Any] = {
                "model": self.model,
                "input": state_str,
                "questions": {"same_entity": q_spec},
            }
        else:
            payload = {
                "model": self.model,
                "state": {"pair": state_str},
                "questions": {"same_entity": q_spec},
            }

        self.calls += 1
        data: dict[str, Any] | None = None
        last_err: str | None = None
        async with self.semaphore:
            for attempt in range(1, 3):
                try:
                    async with self.session.post(
                        self.url, json=payload, headers=self.headers, timeout=self.timeout
                    ) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            last_err = None
                            break
                        err_body = await resp.text()
                        if resp.status in (429, 502, 503, 504) and attempt < 2:
                            retry_after = resp.headers.get("Retry-After")
                            delay = min(15.0, float(retry_after)) if retry_after and retry_after.replace(".", "", 1).isdigit() else 2.0
                            await asyncio.sleep(delay)
                            continue
                        last_err = f"HTTP {resp.status} from {self.url} (model={self.model}): {err_body[:220]}"
                        break
                except Exception as exc:
                    last_err = f"{type(exc).__name__} on {self.url}: {exc}"
                    if attempt < 2:
                        await asyncio.sleep(1.0)
                        continue
                    break

        if data is None:
            self._record_error(last_err or "Empty decider response")
            return False, 0.0, last_err or "empty response"

        self.succeeded += 1

        ans = (data.get("answers") or {}).get("same_entity") or {}
        if not isinstance(ans, dict):
            return False, 0.0, "empty answers"

        if "noul" in ans and ans["noul"] is not None:
            try:
                p_yes = max(0.0, min(1.0, float(ans["noul"])))
            except (TypeError, ValueError):
                p_yes = 0.0
            return p_yes >= 0.5, round(p_yes, 4), f"noul={p_yes:.3f}"

        choice = str(ans.get("choice") or "").strip().lower()
        probs = ans.get("probabilities") or {}
        if isinstance(probs, dict) and "yes" in probs:
            try:
                p_yes = float(probs["yes"])
            except (TypeError, ValueError):
                p_yes = float(ans.get("confidence") or 0.0) if choice == "yes" else 0.0
        else:
            try:
                conf = float(ans.get("confidence") or 0.9)
            except (TypeError, ValueError):
                conf = 0.9
            p_yes = conf if choice == "yes" else max(0.0, 1.0 - conf)

        reason = str(ans.get("reason") or f"choice={choice}")[:200]
        return choice == "yes", round(max(0.0, min(1.0, p_yes)), 4), reason

    async def prune_cluster(
        self,
        nodes: list[EntityNode],
        *,
        min_confidence: float,
    ) -> tuple[list[EntityNode], float, list[dict[str, Any]]]:
        """
        Independently check every non-winner member in `nodes` against the highest-claim-count
        winner node, pruning out any member whose `prob_yes < min_confidence`.
        """
        if len(nodes) < 2:
            return nodes, 0.0, []

        winner, _, _, _ = select_winner_node(nodes)
        others = [n for n in nodes if n.id != winner.id]
        checks = await asyncio.gather(
            *[self.decide_same_entity(winner, cand) for cand in others]
        )

        kept: list[EntityNode] = [winner]
        pruned: list[dict[str, Any]] = []
        kept_scores: list[float] = []

        for cand, (is_same, prob_yes, detail) in zip(others, checks):
            if is_same and prob_yes >= min_confidence:
                kept.append(cand)
                kept_scores.append(prob_yes)
            else:
                pruned.append(
                    {
                        "entity_id": cand.id,
                        "canonical_name": cand.canonical_name,
                        "winner_id": winner.id,
                        "winner_name": winner.canonical_name,
                        "prob_yes": prob_yes,
                        "detail": detail,
                    }
                )

        cluster_conf = min(kept_scores) if kept_scores else 0.0
        return kept, round(cluster_conf, 4), pruned
