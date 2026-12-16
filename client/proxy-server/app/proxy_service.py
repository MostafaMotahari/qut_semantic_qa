import asyncio
import copy
import json
import logging
import math
import time
import uuid
from typing import Any, AsyncGenerator

from fastapi import HTTPException
from fastapi.responses import Response, StreamingResponse
import httpx

from app.config import settings
from app.key_pool import (
    KeyPoolManager,
    KeySlot,
    ProxySlot,
    estimate_request_tokens,
)
from app.models import ProviderSection, ProxyLog
from app.systemone_adapter import (
    UpstreamDeciderMode,
    normalize_upstream_systemone_response,
    prepare_upstream_systemone_request,
)

logger = logging.getLogger("llm_proxy.service")


class RoundRobinState:
    """Thread-safe round-robin counter for rotating provider sections."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._counter = 0

    async def get_and_increment(self, total: int) -> int:
        if total <= 0:
            return 0
        async with self._lock:
            current = self._counter
            self._counter = (self._counter + 1) % 1_000_000
            return current % total


rr_state = RoundRobinState()
key_pool = KeyPoolManager()


def build_upstream_url(base_url: str, endpoint: str) -> str:
    """Safely combine base_url and endpoint, supporting `/v1` and Google AI Studio `/openai`."""
    base = base_url.strip().rstrip("/")
    ep = "/" + endpoint.lstrip("/")
    ep_no_v1 = ep[3:] if ep.startswith("/v1/") else ep

    if base.endswith(ep) or base.endswith(ep_no_v1):
        return base
    if base.endswith(("/v1", "/openai")) and ep.startswith("/v1/"):
        return f"{base}{ep_no_v1}"
    return f"{base}{ep}"


def extract_usage_tokens(data: Any) -> tuple[int | None, int | None]:
    """Extract prompt and completion token counts from an OpenAI response payload."""
    if not isinstance(data, dict):
        return None, None
    usage = data.get("usage")
    if isinstance(usage, dict):
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        return prompt, completion
    return None, None


async def save_proxy_log(
    request_id: uuid.UUID,
    section: ProviderSection | None,
    endpoint: str,
    request_model: str | None,
    resolved_model: str | None,
    request_body: dict | None,
    response_body: Any | None,
    status_code: int | None,
    is_success: bool,
    error_message: str | None,
    latency_ms: int | None,
    tokens_prompt: int | None = None,
    tokens_completion: int | None = None,
    key_hint: str | None = None,
    proxy_hint: str | None = None,
) -> None:
    """Persist a proxy attempt log entry to the PostgreSQL database via Tortoise ORM."""
    try:
        sanitized_req = request_body if isinstance(request_body, (dict, list)) else None
        sanitized_resp = (
            response_body
            if isinstance(response_body, (dict, list))
            else ({"raw": str(response_body)[:2000]} if response_body is not None else None)
        )

        await ProxyLog.create(
            request_id=request_id,
            section_id=section.id if section else None,
            section_name=section.name if section else None,
            key_hint=key_hint,
            proxy_hint=proxy_hint,
            endpoint=endpoint,
            request_model=request_model,
            resolved_model=resolved_model,
            request_body=sanitized_req,
            response_body=sanitized_resp,
            status_code=status_code,
            is_success=is_success,
            error_message=error_message,
            latency_ms=latency_ms,
            tokens_prompt=tokens_prompt,
            tokens_completion=tokens_completion,
        )
    except Exception as e:
        logger.error(f"Failed to persist proxy log via Tortoise: {e}", exc_info=True)


async def resolve_candidate_sections(requested_model: str | None) -> list[ProviderSection]:
    """Resolve matching active provider sections based on requested model."""
    is_general = (
        not requested_model
        or requested_model.strip().lower() in ("general", "default", "auto")
    )

    if is_general:
        sections = await ProviderSection.filter(is_active=True).order_by("priority", "id")
        if not sections:
            raise HTTPException(
                status_code=503,
                detail="No active provider sections configured in LLM proxy",
            )
        return sections

    sections = await ProviderSection.filter(
        is_active=True,
        model__iexact=requested_model.strip(),
    ).order_by("priority", "id")

    if not sections:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{requested_model}' not found in any active provider section",
        )

    return sections


def _build_cooldown_429_response(
    *,
    request_id: uuid.UUID,
    wait_seconds: float,
    reason: str | None,
) -> Response:
    retry_after_int = max(1, int(math.ceil(wait_seconds)))
    if reason == "rpd_exhausted":
        err_type = "daily_quota_exhausted"
        message = (
            f"All upstream API keys exhausted their daily quota (RPD). "
            f"Next key cooldown expires in ~{retry_after_int}s."
        )
    elif reason == "local_tpm_pacing":
        err_type = "tpm_pacing_rate_limit"
        message = (
            f"All upstream API keys reached their local 60s TPM/RPM pacing limit. "
            f"Retry after {retry_after_int}s."
        )
    else:
        err_type = "rate_limit_cooldown"
        message = (
            f"All upstream API keys are temporarily cooling down due to rate limits. "
            f"Retry after {retry_after_int}s."
        )

    return Response(
        content=json.dumps({
            "error": {
                "message": message,
                "type": err_type,
                "request_id": str(request_id),
                "retry_after_seconds": retry_after_int,
            }
        }),
        status_code=429,
        media_type="application/json",
        headers={
            "Retry-After": str(retry_after_int),
            "X-Proxy-Request-Id": str(request_id),
        },
    )


async def forward_streaming_response(
    client: httpx.AsyncClient,
    response: httpx.Response,
    request_id: uuid.UUID,
    slot: KeySlot,
    proxy_slot: ProxySlot | None,
    reserved_tokens: int,
    endpoint: str,
    requested_model: str | None,
    resolved_model: str,
    request_body: dict,
    start_time: float,
) -> StreamingResponse:
    """Wrap an active SSE stream and record final log & token reconciliation upon completion."""
    section = slot.section
    proxy_hint = proxy_slot.proxy_hint if proxy_slot else "direct"

    async def stream_generator() -> AsyncGenerator[bytes, None]:
        total_prompt_tokens = None
        total_comp_tokens = None
        collected_chunks: list[str] = []

        try:
            async for chunk in response.aiter_bytes():
                try:
                    text_chunk = chunk.decode("utf-8", errors="ignore")
                    for line in text_chunk.splitlines():
                        line = line.strip()
                        if line.startswith("data: ") and line != "data: [DONE]":
                            data_str = line[6:]
                            data_json = json.loads(data_str)
                            prompt_t, comp_t = extract_usage_tokens(data_json)
                            if prompt_t is not None:
                                total_prompt_tokens = prompt_t
                            if comp_t is not None:
                                total_comp_tokens = comp_t
                            if len(collected_chunks) < 10:
                                collected_chunks.append(data_str)
                except Exception:
                    pass

                yield chunk

        finally:
            await response.aclose()
            await client.aclose()
            latency = int((time.monotonic() - start_time) * 1000)

            await key_pool.record_success(
                slot,
                reserved_tokens=reserved_tokens,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_comp_tokens,
                proxy_slot=proxy_slot,
            )

            summary = {
                "streaming": True,
                "sample_chunks": collected_chunks[:5],
                "total_chunks_sampled": len(collected_chunks),
            }
            await save_proxy_log(
                request_id=request_id,
                section=section,
                key_hint=slot.key_hint,
                proxy_hint=proxy_hint,
                endpoint=endpoint,
                request_model=requested_model,
                resolved_model=resolved_model,
                request_body=request_body,
                response_body=summary,
                status_code=response.status_code,
                is_success=True,
                error_message=None,
                latency_ms=latency,
                tokens_prompt=total_prompt_tokens,
                tokens_completion=total_comp_tokens,
            )

    return StreamingResponse(
        stream_generator(),
        status_code=response.status_code,
        media_type=response.headers.get("content-type", "text/event-stream"),
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Proxy-Provider": section.name,
            "X-Proxy-Key-Hint": slot.key_hint,
            "X-Proxy-Via": proxy_hint,
            "X-Proxy-Model": resolved_model,
            "X-Proxy-Request-Id": str(request_id),
        },
    )


def _new_httpx_client(timeout_sec: float, proxy_url: str | None) -> httpx.AsyncClient:
    if proxy_url:
        return httpx.AsyncClient(timeout=timeout_sec, proxy=proxy_url)
    return httpx.AsyncClient(timeout=timeout_sec)


async def handle_proxy_request(
    endpoint: str,
    body: dict[str, Any],
) -> Response:
    """Core proxy dispatch with multi-key TPM pacing, sticky/balanced HTTP proxies, and Tortoise logging."""
    request_id = uuid.uuid4()
    requested_model: str | None = body.get("model")
    is_decider_endpoint = endpoint in ("/v1/systemone", "/v1beta/decisions")
    is_stream: bool = bool(body.get("stream", False)) and not is_decider_endpoint
    estimated_tokens = estimate_request_tokens(body)

    sections = await resolve_candidate_sections(requested_model)
    selection = await key_pool.select_candidates(
        sections,
        estimated_tokens=estimated_tokens,
        default_tpm_limit=settings.DEFAULT_TPM_LIMIT,
        default_rpm_limit=settings.DEFAULT_RPM_LIMIT,
        default_cooldown_seconds=settings.TPM_COOLDOWN_SECONDS,
    )

    if not selection.candidates:
        if (
            selection.exhausted_reason == "local_tpm_pacing"
            and selection.wait_seconds <= settings.TPM_PACING_WAIT_SECONDS
        ):
            await asyncio.sleep(selection.wait_seconds)
            selection = await key_pool.select_candidates(
                sections,
                estimated_tokens=estimated_tokens,
                default_tpm_limit=settings.DEFAULT_TPM_LIMIT,
                default_rpm_limit=settings.DEFAULT_RPM_LIMIT,
                default_cooldown_seconds=settings.TPM_COOLDOWN_SECONDS,
            )
        elif (
            selection.exhausted_reason == "tpm_cooldown"
            and settings.COOLDOWN_WAIT_MAX_SECONDS > 0
            and selection.wait_seconds <= settings.COOLDOWN_WAIT_MAX_SECONDS
        ):
            await asyncio.sleep(selection.wait_seconds)
            selection = await key_pool.select_candidates(
                sections,
                estimated_tokens=estimated_tokens,
                default_tpm_limit=settings.DEFAULT_TPM_LIMIT,
                default_rpm_limit=settings.DEFAULT_RPM_LIMIT,
                default_cooldown_seconds=settings.TPM_COOLDOWN_SECONDS,
            )

    if not selection.candidates:
        if selection.exhausted_reason in ("tpm_cooldown", "rpd_exhausted", "local_tpm_pacing"):
            return _build_cooldown_429_response(
                request_id=request_id,
                wait_seconds=selection.wait_seconds,
                reason=selection.exhausted_reason,
            )
        return Response(
            content=json.dumps({
                "error": {
                    "message": "No healthy provider keys available (all in auth/error cooldown).",
                    "type": "proxy_no_healthy_keys",
                    "request_id": str(request_id),
                    "retry_after_seconds": max(1, int(math.ceil(selection.wait_seconds))),
                }
            }),
            status_code=503,
            media_type="application/json",
            headers={
                "Retry-After": str(max(1, int(math.ceil(selection.wait_seconds)))),
                "X-Proxy-Request-Id": str(request_id),
            },
        )

    candidates = selection.candidates
    last_error_detail: str = "Unknown proxy error"
    last_status_code: int = 502
    last_error_body: Any = None
    last_retry_after: int | None = None
    saw_rpd_only = True

    for attempt, slot in enumerate(candidates):
        section = slot.section
        resolved_model = section.model
        sysone_mode: UpstreamDeciderMode | None = None

        if is_decider_endpoint:
            sysone_mode, target_url, forward_body = prepare_upstream_systemone_request(
                section, body, incoming_endpoint=endpoint
            )
        else:
            target_url = build_upstream_url(section.base_url, endpoint)
            forward_body = copy.deepcopy(body)
            forward_body["model"] = resolved_model

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json" if not is_stream else "text/event-stream",
        }
        if slot.api_key:
            if sysone_mode == "gemini_decisions" and not slot.api_key.startswith("ya29."):
                headers["x-goog-api-key"] = slot.api_key
            else:
                headers["Authorization"] = f"Bearer {slot.api_key}"

        timeout_sec = float(section.timeout_seconds or settings.DEFAULT_TIMEOUT)
        max_proxy_hops = min(len(slot.proxy_urls), 3) if slot.proxy_urls else 1
        tried_proxy_ids: set[str] = set()

        for proxy_hop in range(max_proxy_hops):
            proxy_slot = await key_pool.acquire_proxy_for_slot(
                slot,
                exclude_proxy_ids=tried_proxy_ids,
            )
            if proxy_slot is not None:
                tried_proxy_ids.add(proxy_slot.proxy_id)
            proxy_hint = proxy_slot.proxy_hint if proxy_slot else "direct"
            proxy_url = proxy_slot.proxy_url if proxy_slot else None

            start_time = time.monotonic()
            reserved_tokens = await key_pool.reserve_attempt(slot, estimated_tokens)
            client = _new_httpx_client(timeout_sec, proxy_url)

            try:
                if is_stream:
                    req = client.build_request("POST", target_url, json=forward_body, headers=headers)
                    upstream_resp = await client.send(req, stream=True)

                    if upstream_resp.status_code < 400:
                        return await forward_streaming_response(
                            client=client,
                            response=upstream_resp,
                            request_id=request_id,
                            slot=slot,
                            proxy_slot=proxy_slot,
                            reserved_tokens=reserved_tokens,
                            endpoint=endpoint,
                            requested_model=requested_model,
                            resolved_model=resolved_model,
                            request_body=body,
                            start_time=start_time,
                        )

                    error_bytes = await upstream_resp.aread()
                    await upstream_resp.aclose()
                    await client.aclose()

                    latency = int((time.monotonic() - start_time) * 1000)
                    raw_err_text = error_bytes.decode("utf-8", errors="ignore")
                    try:
                        error_json = json.loads(raw_err_text)
                    except Exception:
                        error_json = {"raw": raw_err_text[:2000]}

                    if upstream_resp.status_code == 407 and proxy_slot is not None:
                        saw_rpd_only = False
                        await key_pool.record_proxy_failure(
                            slot,
                            proxy_slot,
                            cooldown_sec=settings.PROXY_FAILURE_COOLDOWN_SECONDS,
                            error_msg=f"HTTP 407 Proxy Auth: {raw_err_text[:200]}",
                        )
                        last_status_code = 502
                        last_error_body = error_json
                        last_error_detail = f"HTTP proxy {proxy_hint} returned 407 Proxy Auth Required"
                        await save_proxy_log(
                            request_id=request_id,
                            section=section,
                            key_hint=slot.key_hint,
                            proxy_hint=proxy_hint,
                            endpoint=endpoint,
                            request_model=requested_model,
                            resolved_model=resolved_model,
                            request_body=body,
                            response_body=error_json,
                            status_code=407,
                            is_success=False,
                            error_message=last_error_detail,
                            latency_ms=latency,
                        )
                        continue

                    err_kind, cooldown_sec, should_failover = await key_pool.record_failure(
                        slot,
                        status_code=upstream_resp.status_code,
                        body_text=raw_err_text,
                        headers=upstream_resp.headers,
                        proxy_slot=proxy_slot,
                        max_cooldown=settings.MAX_COOLDOWN_SECONDS,
                        rpd_cooldown=settings.RPD_COOLDOWN_SECONDS,
                        auth_cooldown=settings.AUTH_ERROR_COOLDOWN_SECONDS,
                        transient_cooldown=settings.TRANSIENT_COOLDOWN_SECONDS,
                        proxy_cooldown=settings.PROXY_FAILURE_COOLDOWN_SECONDS,
                    )
                    if err_kind != "rpd_quota_exhausted":
                        saw_rpd_only = False

                    last_status_code = upstream_resp.status_code
                    last_error_body = error_json
                    last_error_detail = (
                        f"Provider '{section.name}' ({slot.key_hint} via {proxy_hint}) returned HTTP "
                        f"{upstream_resp.status_code} ({err_kind})"
                    )
                    if cooldown_sec > 0:
                        last_retry_after = int(math.ceil(cooldown_sec))

                    await save_proxy_log(
                        request_id=request_id,
                        section=section,
                        key_hint=slot.key_hint,
                        proxy_hint=proxy_hint,
                        endpoint=endpoint,
                        request_model=requested_model,
                        resolved_model=resolved_model,
                        request_body=body,
                        response_body=error_json,
                        status_code=upstream_resp.status_code,
                        is_success=False,
                        error_message=last_error_detail,
                        latency_ms=latency,
                    )

                    if not should_failover:
                        return Response(
                            content=error_bytes,
                            status_code=upstream_resp.status_code,
                            media_type="application/json",
                            headers={
                                "X-Proxy-Provider": section.name,
                                "X-Proxy-Key-Hint": slot.key_hint,
                                "X-Proxy-Via": proxy_hint,
                                "X-Proxy-Request-Id": str(request_id),
                            },
                        )

                    logger.warning(
                        f"Attempt {attempt + 1}/{len(candidates)} on '{section.name}' "
                        f"({slot.key_hint} via {proxy_hint}) failed HTTP {upstream_resp.status_code} "
                        f"[{err_kind}, cooldown={cooldown_sec:.0f}s]. Rotating..."
                    )
                    break  # Move to next API key

                else:
                    async with client:
                        resp = await client.post(target_url, json=forward_body, headers=headers)
                        if (
                            resp.status_code == 400
                            and sysone_mode == "chat_completions"
                            and "response_format" in forward_body
                        ):
                            retry_body = dict(forward_body)
                            retry_body.pop("response_format", None)
                            resp = await client.post(target_url, json=retry_body, headers=headers)
                        latency = int((time.monotonic() - start_time) * 1000)

                        if resp.status_code < 400:
                            try:
                                resp_json = resp.json()
                            except Exception:
                                resp_json = None

                            out_bytes = resp.content
                            if is_decider_endpoint and sysone_mode is not None:
                                try:
                                    resp_json, prompt_tokens, comp_tokens = normalize_upstream_systemone_response(
                                        sysone_mode,
                                        body,
                                        resp_json,
                                        incoming_endpoint=endpoint,
                                    )
                                    out_bytes = json.dumps(resp_json, ensure_ascii=False).encode("utf-8")
                                except Exception as parse_exc:
                                    last_status_code = 502
                                    last_error_detail = f"Invalid decider JSON from '{section.name}': {parse_exc}"
                                    last_error_body = {"raw": resp.text[:1000]}
                                    await save_proxy_log(
                                        request_id=request_id,
                                        section=section,
                                        key_hint=slot.key_hint,
                                        proxy_hint=proxy_hint,
                                        endpoint=endpoint,
                                        request_model=requested_model,
                                        resolved_model=resolved_model,
                                        request_body=body,
                                        response_body=last_error_body,
                                        status_code=502,
                                        is_success=False,
                                        error_message=last_error_detail,
                                        latency_ms=latency,
                                    )
                                    break
                            else:
                                prompt_tokens, comp_tokens = extract_usage_tokens(resp_json)

                            await key_pool.record_success(
                                slot,
                                reserved_tokens=reserved_tokens,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=comp_tokens,
                                proxy_slot=proxy_slot,
                            )

                            await save_proxy_log(
                                request_id=request_id,
                                section=section,
                                key_hint=slot.key_hint,
                                proxy_hint=proxy_hint,
                                endpoint=endpoint,
                                request_model=requested_model,
                                resolved_model=resolved_model,
                                request_body=body,
                                response_body=resp_json,
                                status_code=resp.status_code,
                                is_success=True,
                                error_message=None,
                                latency_ms=latency,
                                tokens_prompt=prompt_tokens,
                                tokens_completion=comp_tokens,
                            )

                            return Response(
                                content=out_bytes,
                                status_code=resp.status_code,
                                media_type="application/json",
                                headers={
                                    "X-Proxy-Provider": section.name,
                                    "X-Proxy-Key-Hint": slot.key_hint,
                                    "X-Proxy-Via": proxy_hint,
                                    "X-Proxy-Model": resolved_model,
                                    "X-Proxy-Request-Id": str(request_id),
                                    "X-Proxy-Latency-Ms": str(latency),
                                },
                            )

                        raw_err_text = resp.text
                        try:
                            resp_json = resp.json()
                        except Exception:
                            resp_json = {"raw": raw_err_text[:2000]}

                        if resp.status_code == 407 and proxy_slot is not None:
                            saw_rpd_only = False
                            await key_pool.record_proxy_failure(
                                slot,
                                proxy_slot,
                                cooldown_sec=settings.PROXY_FAILURE_COOLDOWN_SECONDS,
                                error_msg=f"HTTP 407 Proxy Auth: {raw_err_text[:200]}",
                            )
                            last_status_code = 502
                            last_error_body = resp_json
                            last_error_detail = f"HTTP proxy {proxy_hint} returned 407 Proxy Auth Required"
                            await save_proxy_log(
                                request_id=request_id,
                                section=section,
                                key_hint=slot.key_hint,
                                proxy_hint=proxy_hint,
                                endpoint=endpoint,
                                request_model=requested_model,
                                resolved_model=resolved_model,
                                request_body=body,
                                response_body=resp_json,
                                status_code=407,
                                is_success=False,
                                error_message=last_error_detail,
                                latency_ms=latency,
                            )
                            continue

                        err_kind, cooldown_sec, should_failover = await key_pool.record_failure(
                            slot,
                            status_code=resp.status_code,
                            body_text=raw_err_text,
                            headers=resp.headers,
                            proxy_slot=proxy_slot,
                            max_cooldown=settings.MAX_COOLDOWN_SECONDS,
                            rpd_cooldown=settings.RPD_COOLDOWN_SECONDS,
                            auth_cooldown=settings.AUTH_ERROR_COOLDOWN_SECONDS,
                            transient_cooldown=settings.TRANSIENT_COOLDOWN_SECONDS,
                            proxy_cooldown=settings.PROXY_FAILURE_COOLDOWN_SECONDS,
                        )
                        if err_kind != "rpd_quota_exhausted":
                            saw_rpd_only = False

                        last_status_code = resp.status_code
                        last_error_body = resp_json
                        last_error_detail = (
                            f"Provider '{section.name}' ({slot.key_hint} via {proxy_hint}) returned HTTP "
                            f"{resp.status_code} ({err_kind})"
                        )
                        if cooldown_sec > 0:
                            last_retry_after = int(math.ceil(cooldown_sec))

                        await save_proxy_log(
                            request_id=request_id,
                            section=section,
                            key_hint=slot.key_hint,
                            proxy_hint=proxy_hint,
                            endpoint=endpoint,
                            request_model=requested_model,
                            resolved_model=resolved_model,
                            request_body=body,
                            response_body=resp_json,
                            status_code=resp.status_code,
                            is_success=False,
                            error_message=last_error_detail,
                            latency_ms=latency,
                        )

                        if not should_failover:
                            return Response(
                                content=resp.content,
                                status_code=resp.status_code,
                                media_type="application/json",
                                headers={
                                    "X-Proxy-Provider": section.name,
                                    "X-Proxy-Key-Hint": slot.key_hint,
                                    "X-Proxy-Via": proxy_hint,
                                    "X-Proxy-Request-Id": str(request_id),
                                },
                            )

                        logger.warning(
                            f"Attempt {attempt + 1}/{len(candidates)} on '{section.name}' "
                            f"({slot.key_hint} via {proxy_hint}) failed HTTP {resp.status_code} "
                            f"[{err_kind}, cooldown={cooldown_sec:.0f}s]. Rotating..."
                        )
                        break  # Move to next API key

            except (httpx.TimeoutException, httpx.ConnectError, httpx.ProxyError, httpx.RequestError) as net_err:
                saw_rpd_only = False
                latency = int((time.monotonic() - start_time) * 1000)
                err_msg = f"{type(net_err).__name__}: {str(net_err)}"
                last_status_code = 504 if isinstance(net_err, httpx.TimeoutException) else 502
                last_error_detail = (
                    f"Provider '{section.name}' ({slot.key_hint} via {proxy_hint}) network error: {err_msg}"
                )
                last_error_body = {"error": err_msg}

                if proxy_slot is not None:
                    # Proxy/network error: rotate to an unused/least-used proxy without blaming API key
                    await key_pool.record_proxy_failure(
                        slot,
                        proxy_slot,
                        cooldown_sec=settings.PROXY_FAILURE_COOLDOWN_SECONDS,
                        error_msg=err_msg,
                    )
                else:
                    await key_pool.record_failure(
                        slot,
                        status_code=last_status_code,
                        body_text=err_msg,
                        transient_cooldown=settings.TRANSIENT_COOLDOWN_SECONDS,
                    )

                await save_proxy_log(
                    request_id=request_id,
                    section=section,
                    key_hint=slot.key_hint,
                    proxy_hint=proxy_hint,
                    endpoint=endpoint,
                    request_model=requested_model,
                    resolved_model=resolved_model,
                    request_body=body,
                    response_body=last_error_body,
                    status_code=last_status_code,
                    is_success=False,
                    error_message=last_error_detail,
                    latency_ms=latency,
                )

                logger.warning(
                    f"Attempt {attempt + 1}/{len(candidates)} hop {proxy_hop + 1}/{max_proxy_hops} on "
                    f"'{section.name}' ({slot.key_hint} via {proxy_hint}) network/proxy error: {err_msg}. Rotating..."
                )
                continue

    logger.error(f"All {len(candidates)} key slot(s) failed for request {request_id}")
    resp_headers = {"X-Proxy-Request-Id": str(request_id)}
    if last_status_code == 429 and last_retry_after:
        resp_headers["Retry-After"] = str(last_retry_after)

    err_type = (
        "daily_quota_exhausted"
        if (last_status_code == 429 and saw_rpd_only)
        else ("rate_limit_cooldown" if last_status_code == 429 else "proxy_all_providers_failed")
    )

    payload_error: dict[str, Any] = {
        "message": (
            "All configured provider keys exhausted daily quota (RPD)."
            if err_type == "daily_quota_exhausted"
            else (
                f"All configured provider keys are temporarily rate-limited. Retry after {last_retry_after or 60}s."
                if err_type == "rate_limit_cooldown"
                else f"All configured provider keys failed. Last error: {last_error_detail}"
            )
        ),
        "type": err_type,
        "request_id": str(request_id),
    }
    if err_type != "rate_limit_cooldown":
        payload_error["details"] = last_error_body
    if last_retry_after:
        payload_error["retry_after_seconds"] = last_retry_after

    return Response(
        content=json.dumps({"error": payload_error}),
        status_code=last_status_code,
        media_type="application/json",
        headers=resp_headers,
    )
