"""
CPU-only ParsBERT NER microservice (`HooshvareLab/bert-fa-zwnj-base-ner`).

Exposes:
  - GET  /health   -> readiness probe (returns 200 after model loads & passes probe)
  - POST /extract  -> extracts deduplicated Persian NER spans + hashtags
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, pipeline

NER_MODEL_REPO = os.getenv("NER_MODEL_REPO", "HooshvareLab/bert-fa-zwnj-base-ner")
NER_CPU_THREADS = max(1, int(os.getenv("NER_CPU_THREADS", "4")))
NER_MAX_WORKERS = max(1, int(os.getenv("NER_MAX_WORKERS", "1")))
DEFAULT_SCORE_THRESHOLD = float(os.getenv("NER_SCORE_THRESHOLD", "0.45"))
DEFAULT_MAX_WINDOWS = int(os.getenv("NER_MAX_WINDOWS", "4"))
DEFAULT_WINDOW_CHARS = int(os.getenv("NER_WINDOW_CHARS", "850"))
MAX_WINDOW_TOKENS = int(os.getenv("NER_MAX_WINDOW_TOKENS", "450"))

KEEP_NER_TAGS = {"PER", "ORG", "LOC", "FAC", "PRO", "EVE"}
TURN_HEADER_RE = re.compile(r"^\[[^\]]+\]:\s*", flags=re.MULTILINE)
HASHTAG_RE = re.compile(r"#([\w\u200c]+)")
WHITESPACE_RE = re.compile(r"\s+")
ARABIC_TO_PERSIAN = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک"})


def _remove_invisible_characters(text: str) -> str:
    result: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp in (0x200C, 0x200D):
            result.append(ch)
            continue
        if unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        result.append(ch)
    return "".join(result)


def normalize_lookup_key(text: str | None) -> str:
    """Canonical lowercase key matching prompt_spec.normalize_lookup_key."""
    if text is None:
        return ""
    cleaned = unicodedata.normalize("NFKC", text).translate(ARABIC_TO_PERSIAN)
    cleaned = _remove_invisible_characters(cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned.casefold()


def clean_for_ner(text: str) -> str:
    return TURN_HEADER_RE.sub("", text).strip()


class NerRequest(BaseModel):
    text: str = Field(..., description="Conversation transcript or plain Persian text")
    max_windows: int = Field(default=DEFAULT_MAX_WINDOWS, ge=1, le=32)
    window_chars: int = Field(default=DEFAULT_WINDOW_CHARS, ge=100, le=2000)
    score_threshold: float = Field(default=DEFAULT_SCORE_THRESHOLD, ge=0.0, le=1.0)


class NerResponse(BaseModel):
    spans: list[str]
    count: int
    elapsed_ms: float


class _NerState:
    tokenizer: Any = None
    pipe: Any = None
    executor: ThreadPoolExecutor | None = None
    ready: bool = False


state = _NerState()


def _split_into_windows(
    cleaned: str,
    max_windows: int,
    window_chars: int,
) -> list[str]:
    """Split text into bounded character & token windows safe for 512-token BERT."""
    windows: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for line in cleaned.splitlines():
        ln = line.strip()
        if not ln:
            continue
        ln = ln[:window_chars]
        if buf and buf_len + len(ln) + 1 > window_chars:
            windows.append("\n".join(buf))
            if len(windows) >= max_windows:
                break
            buf = [ln]
            buf_len = len(ln)
        else:
            buf.append(ln)
            buf_len += len(ln) + 1

    if buf and len(windows) < max_windows:
        windows.append("\n".join(buf))

    if not windows or state.tokenizer is None:
        return windows

    safe_windows: list[str] = []
    for win in windows:
        token_ids = state.tokenizer.encode(win, add_special_tokens=False)
        if len(token_ids) <= MAX_WINDOW_TOKENS:
            safe_windows.append(win)
        else:
            truncated = state.tokenizer.decode(
                token_ids[:MAX_WINDOW_TOKENS],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()
            if truncated:
                safe_windows.append(truncated)
    return safe_windows


def _extract_spans_sync(
    text: str,
    max_windows: int,
    window_chars: int,
    score_threshold: float,
) -> list[str]:
    cleaned = clean_for_ner(text)
    if not cleaned:
        return []

    windows = _split_into_windows(cleaned, max_windows=max_windows, window_chars=window_chars)
    seen: set[str] = set()
    spans: list[str] = []

    if windows:
        with torch.inference_mode():
            results = state.pipe(windows, batch_size=len(windows))
        if results and isinstance(results[0], dict):
            results = [results]

        for win_ents in results:
            for ent in win_ents:
                if (
                    ent.get("entity_group") not in KEEP_NER_TAGS
                    or float(ent.get("score", 0.0)) < score_threshold
                ):
                    continue
                word = (
                    str(ent.get("word") or "")
                    .replace("##", "")
                    .strip(" \t\r\n،,.!؟?;:\"'()[]")
                )
                if len(word) >= 2:
                    nk = normalize_lookup_key(word)
                    if nk and nk not in seen:
                        seen.add(nk)
                        spans.append(word)

    for ht in HASHTAG_RE.findall(cleaned):
        ht_clean = ht.replace("_", " ").replace("\u200c", " ").strip()
        nk = normalize_lookup_key(ht_clean)
        if len(nk) >= 2 and nk not in seen:
            seen.add(nk)
            spans.append(ht_clean)

    return spans


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.environ.setdefault("OMP_NUM_THREADS", str(NER_CPU_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(NER_CPU_THREADS))
    torch.set_num_threads(NER_CPU_THREADS)

    state.tokenizer = AutoTokenizer.from_pretrained(NER_MODEL_REPO, model_max_length=512)
    state.tokenizer.model_max_length = 512
    state.pipe = pipeline(
        "token-classification",
        model=NER_MODEL_REPO,
        tokenizer=state.tokenizer,
        aggregation_strategy="simple",
        device=-1,
    )
    state.executor = ThreadPoolExecutor(max_workers=NER_MAX_WORKERS, thread_name_prefix="parsbert-ner")

    probe = _extract_spans_sync(
        "دکتر احمدی در دانشگاه صنعتی قم تدریس می‌کند.",
        max_windows=DEFAULT_MAX_WINDOWS,
        window_chars=DEFAULT_WINDOW_CHARS,
        score_threshold=DEFAULT_SCORE_THRESHOLD,
    )
    print(f"ParsBERT NER ready on CPU (threads={NER_CPU_THREADS}, probe_spans={len(probe)})")
    state.ready = True
    try:
        yield
    finally:
        state.ready = False
        if state.executor is not None:
            state.executor.shutdown(wait=True)


app = FastAPI(
    title="ParsBERT NER Service (CPU)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    if not state.ready:
        raise HTTPException(status_code=503, detail="NER model is still loading")
    return {"status": "ok", "model": NER_MODEL_REPO, "device": "cpu"}


@app.post("/extract", response_model=NerResponse)
@app.post("/v1/ner", response_model=NerResponse)
async def extract_entities(req: NerRequest) -> NerResponse:
    if not state.ready or state.executor is None:
        raise HTTPException(status_code=503, detail="NER model is not ready")

    t0 = time.monotonic()
    loop = asyncio.get_running_loop()
    spans = await loop.run_in_executor(
        state.executor,
        _extract_spans_sync,
        req.text,
        req.max_windows,
        req.window_chars,
        req.score_threshold,
    )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return NerResponse(spans=spans, count=len(spans), elapsed_ms=elapsed_ms)
