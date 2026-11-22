import asyncio
import copy
import json
import logging
import time
import uuid
from typing import Any, AsyncGenerator

from fastapi import HTTPException
from fastapi.responses import Response, StreamingResponse
import httpx

from app.config import settings
from app.models import ProviderSection, ProxyLog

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


def build_upstream_url(base_url: str, endpoint: str) -> str:
    """Safely combine base_url and endpoint, avoiding duplicate /v1 paths."""
    base = base_url.rstrip("/")
    ep = "/" + endpoint.lstrip("/")

    if base.endswith("/v1") and ep.startswith("/v1/"):
        return f"{base}{ep[3:]}"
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
    """Resolve candidate provider sections based on requested model and rotation policy.

    Rules:
    - If model is None, empty, or 'general' (case-insensitive):
      Select all active sections, rotated by round-robin counter.
    - If model is strictly specified:
      Select active sections matching section.model == requested_model.
      If none exist: raise 404.
    """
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

        total = len(sections)
        offset = await rr_state.get_and_increment(total)
        return [sections[(offset + i) % total] for i in range(total)]

    else:
        # Strictly specified model
        sections = await ProviderSection.filter(
            is_active=True,
            model__iexact=requested_model.strip(),
        ).order_by("priority", "id")

        if not sections:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{requested_model}' not found in any active provider section",
            )

        if len(sections) > 1:
            total = len(sections)
            offset = await rr_state.get_and_increment(total)
            return [sections[(offset + i) % total] for i in range(total)]

        return sections


async def forward_streaming_response(
    client: httpx.AsyncClient,
    response: httpx.Response,
    request_id: uuid.UUID,
    section: ProviderSection,
    endpoint: str,
    requested_model: str | None,
    resolved_model: str,
    request_body: dict,
    start_time: float,
) -> StreamingResponse:
    """Wrap an active SSE stream and record final log upon stream completion."""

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

            summary = {
                "streaming": True,
                "sample_chunks": collected_chunks[:5],
                "total_chunks_sampled": len(collected_chunks),
            }
            await save_proxy_log(
                request_id=request_id,
                section=section,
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
            "X-Proxy-Model": resolved_model,
            "X-Proxy-Request-Id": str(request_id),
        },
    )


async def handle_proxy_request(
    endpoint: str,
    body: dict[str, Any],
) -> Response:
    """Core proxy dispatch with round-robin provider rotation, retries, and Tortoise logging."""
    request_id = uuid.uuid4()
    requested_model: str | None = body.get("model")
    is_stream: bool = bool(body.get("stream", False))

    candidates = await resolve_candidate_sections(requested_model)

    last_error_detail: str = "Unknown proxy error"
    last_status_code: int = 502
    last_error_body: Any = None

    for attempt, section in enumerate(candidates):
        target_url = build_upstream_url(section.base_url, endpoint)
        resolved_model = section.model

        forward_body = copy.deepcopy(body)
        forward_body["model"] = resolved_model

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json" if not is_stream else "text/event-stream",
        }
        if section.api_key and section.api_key.strip() and section.api_key.lower() not in ("none", "null", ""):
            headers["Authorization"] = f"Bearer {section.api_key.strip()}"

        timeout_sec = float(section.timeout_seconds or settings.DEFAULT_TIMEOUT)
        start_time = time.monotonic()

        client = httpx.AsyncClient(timeout=timeout_sec)

        try:
            if is_stream:
                req = client.build_request("POST", target_url, json=forward_body, headers=headers)
                upstream_resp = await client.send(req, stream=True)

                if upstream_resp.status_code < 400:
                    return await forward_streaming_response(
                        client=client,
                        response=upstream_resp,
                        request_id=request_id,
                        section=section,
                        endpoint=endpoint,
                        requested_model=requested_model,
                        resolved_model=resolved_model,
                        request_body=body,
                        start_time=start_time,
                    )
                else:
                    error_bytes = await upstream_resp.aread()
                    await upstream_resp.aclose()
                    await client.aclose()

                    latency = int((time.monotonic() - start_time) * 1000)
                    try:
                        error_json = json.loads(error_bytes.decode("utf-8"))
                    except Exception:
                        error_json = {"raw": error_bytes.decode("utf-8", errors="ignore")}

                    last_status_code = upstream_resp.status_code
                    last_error_body = error_json
                    last_error_detail = f"Provider '{section.name}' returned status {upstream_resp.status_code}"

                    await save_proxy_log(
                        request_id=request_id,
                        section=section,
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

                    logger.warning(
                        f"Attempt {attempt + 1}/{len(candidates)} on section '{section.name}' "
                        f"failed with HTTP {upstream_resp.status_code}. Retrying next provider..."
                    )
                    continue

            else:
                async with client:
                    resp = await client.post(target_url, json=forward_body, headers=headers)
                    latency = int((time.monotonic() - start_time) * 1000)

                    if resp.status_code < 400:
                        try:
                            resp_json = resp.json()
                        except Exception:
                            resp_json = None

                        prompt_tokens, comp_tokens = extract_usage_tokens(resp_json)

                        await save_proxy_log(
                            request_id=request_id,
                            section=section,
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
                            content=resp.content,
                            status_code=resp.status_code,
                            media_type="application/json",
                            headers={
                                "X-Proxy-Provider": section.name,
                                "X-Proxy-Model": resolved_model,
                                "X-Proxy-Request-Id": str(request_id),
                                "X-Proxy-Latency-Ms": str(latency),
                            },
                        )
                    else:
                        try:
                            resp_json = resp.json()
                        except Exception:
                            resp_json = {"raw": resp.text[:2000]}

                        last_status_code = resp.status_code
                        last_error_body = resp_json
                        last_error_detail = f"Provider '{section.name}' returned status {resp.status_code}"

                        await save_proxy_log(
                            request_id=request_id,
                            section=section,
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

                        logger.warning(
                            f"Attempt {attempt + 1}/{len(candidates)} on section '{section.name}' "
                            f"failed with HTTP {resp.status_code}. Retrying next provider..."
                        )
                        continue

        except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError) as net_err:
            latency = int((time.monotonic() - start_time) * 1000)
            err_msg = f"{type(net_err).__name__}: {str(net_err)}"
            last_status_code = 504 if isinstance(net_err, httpx.TimeoutException) else 502
            last_error_detail = f"Provider '{section.name}' network error: {err_msg}"
            last_error_body = {"error": err_msg}

            await save_proxy_log(
                request_id=request_id,
                section=section,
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
                f"Attempt {attempt + 1}/{len(candidates)} on section '{section.name}' "
                f"encountered network error: {err_msg}. Retrying next provider..."
            )
            continue

    logger.error(f"All {len(candidates)} providers failed for request {request_id}")
    return Response(
        content=json.dumps({
            "error": {
                "message": f"All configured providers failed. Last error: {last_error_detail}",
                "type": "proxy_all_providers_failed",
                "request_id": str(request_id),
                "details": last_error_body,
            }
        }),
        status_code=last_status_code,
        media_type="application/json",
        headers={"X-Proxy-Request-Id": str(request_id)},
    )
