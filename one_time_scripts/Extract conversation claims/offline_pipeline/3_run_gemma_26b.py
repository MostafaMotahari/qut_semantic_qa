"""
Step 3 (GPU Machine / molab.marimo.io): Run Gemma 4 26B-A4B sequentially on
exported QUT conversations using `gpu_transfer_bundle.tar.gz` and the 3 public
helpers in `catalog_helpers.py` (`get_prompt`, `create_entity`, `create_topic`).

Key guarantees:
  - Strictly sequential execution (`concurrency = 1`) so every conversation sees
    all entities & topics discovered in previous conversations.
  - Uses `catalog_helpers.get_prompt(...)`, `create_entity(...)`, and
    `create_topic(...)` with exact two-pass topic parent linking & claim-ref
    fallback parity with `extract_claims.py`.
  - Enforces context window guard without truncating `conversation_text`
    (oversized items go to `deferred.jsonl`).
  - Crash-safe incremental append + `fsync` to `responses.jsonl` after every
    single conversation, with seamless resume across 12h cloud sessions.
  - Supports both `vllm` (recommended for 96 GB RTX PRO 6000 Blackwell) and
    `transformers` (`>= 5.5.0`) backends, and packages compact `.tar.gz` results
    compatible with Step 4 (`4_restore_to_db.py`).

CLI usage:
    python3 3_run_gemma_26b.py --limit 10
    python3 3_run_gemma_26b.py --backend vllm --max-runtime-minutes 660
"""

from __future__ import annotations

import argparse
from dataclasses import fields as dataclass_fields, is_dataclass
import gc
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable, Protocol, TypedDict

# ============================================================
# Constants & Regexes
# ============================================================

DEFAULT_MODEL_ID = "google/gemma-4-26B-A4B-it"
BUNDLE_FILENAME = "gpu_transfer_bundle.tar.gz"
RESULTS_ARCHIVE_NAME = "results_for_local_db.tar.gz"

ALLOWED_CLAIM_TYPES = frozenset({
    "fact",
    "opinion",
    "experience",
    "recommendation",
    "warning",
    "question",
    "rumor",
    "announcement",
    "other",
})
ALLOWED_SENTIMENTS = frozenset({"positive", "negative", "neutral", "mixed"})

GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>\s*thought\b.*?<channel\|>", re.DOTALL | re.IGNORECASE)
GENERIC_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
GEMMA4_TURN_TOKENS_RE = re.compile(r"(?:<\|turn>|<turn\|>|<eos>)", re.IGNORECASE)

_ENGINE_CACHE: dict[tuple[Any, ...], Any] = {}


# ============================================================
# Workspace Discovery & Safe Bundle Extraction
# ============================================================


class WorkspacePaths:
    def __init__(
        self,
        *,
        root_dir: Path,
        pipeline_dir: Path,
        artifacts_dir: Path,
        bundle_path: Path | None,
        conversations_path: Path,
        prompts_path: Path,
        entities_path: Path,
        topics_path: Path,
        responses_path: Path,
        responses_gz_path: Path,
        deferred_path: Path,
        failed_path: Path,
        summary_path: Path,
        results_archive_path: Path,
    ) -> None:
        self.root_dir = root_dir
        self.pipeline_dir = pipeline_dir
        self.artifacts_dir = artifacts_dir
        self.bundle_path = bundle_path
        self.conversations_path = conversations_path
        self.prompts_path = prompts_path
        self.entities_path = entities_path
        self.topics_path = topics_path
        self.responses_path = responses_path
        self.responses_gz_path = responses_gz_path
        self.deferred_path = deferred_path
        self.failed_path = failed_path
        self.summary_path = summary_path
        self.results_archive_path = results_archive_path


def _pick_existing_or_default(directory: Path, gz_name: str, plain_name: str) -> Path:
    gz_path = directory / gz_name
    plain_path = directory / plain_name
    if gz_path.exists():
        return gz_path
    if plain_path.exists():
        return plain_path
    return gz_path


def _find_bundle_file(search_roots: list[Path]) -> Path | None:
    for base in search_roots:
        candidate = base / BUNDLE_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> list[str]:
    """
    Safely extract `gpu_transfer_bundle.tar.gz` into `dest_dir`.

    Never overwrites existing `entities.json*` or `topics.json*` files that
    already have accumulated catalog progress from an earlier session.
    """
    dest_resolved = dest_dir.resolve()
    extracted: list[str] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (dest_resolved / member.name).resolve()
            if not str(member_path).startswith(str(dest_resolved) + os.sep) and member_path != dest_resolved:
                raise ValueError(f"Unsafe path in archive {archive_path}: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing symlink member in archive {archive_path}: {member.name}")

            target = dest_resolved / member.name
            if member.isfile() and target.exists():
                lname = target.name.lower()
                if lname.startswith("entities.json") or lname.startswith("topics.json"):
                    if target.stat().st_size > 0:
                        continue
            tf.extract(member, dest_resolved)
            if member.isfile():
                extracted.append(member.name)
    return extracted


def _find_pipeline_dir(search_roots: list[Path]) -> Path | None:
    for base in search_roots:
        for candidate in (base, base / "offline_pipeline"):
            if (candidate / "prompt_spec.py").is_file() and (candidate / "catalog_helpers.py").is_file():
                return candidate.resolve()
    return None


def prepare_workspace(work_dir: str | Path | None = None) -> WorkspacePaths:
    """
    Locate or unpack `gpu_transfer_bundle.tar.gz`, verify Step 1 artifacts,
    and return canonical `WorkspacePaths`.
    """
    script_dir = Path(__file__).resolve().parent
    cwd = Path(work_dir).resolve() if work_dir else Path.cwd().resolve()
    search_roots = list(dict.fromkeys([cwd, script_dir, script_dir.parent]))

    bundle_path = _find_bundle_file(search_roots)
    pipeline_dir = _find_pipeline_dir(search_roots)

    if bundle_path is not None:
        extract_target = bundle_path.parent
        # Unpack if pipeline modules or conversations export are missing.
        need_unpack = (
            pipeline_dir is None
            or not (
                (pipeline_dir / "artifacts" / "conversations_min.json.gz").exists()
                or (pipeline_dir / "artifacts" / "conversations_min.json").exists()
            )
        )
        if need_unpack:
            _safe_extract_tar_gz(bundle_path, extract_target)
            pipeline_dir = _find_pipeline_dir([extract_target, *search_roots])

    if pipeline_dir is None:
        raise FileNotFoundError(
            f"Could not find `offline_pipeline/` (`prompt_spec.py` + `catalog_helpers.py`) "
            f"or `{BUNDLE_FILENAME}` in {search_roots}. Upload `{BUNDLE_FILENAME}` first."
        )

    artifacts_dir = pipeline_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    conversations_path = _pick_existing_or_default(
        artifacts_dir, "conversations_min.json.gz", "conversations_min.json"
    )
    if not conversations_path.exists():
        raise FileNotFoundError(
            f"Missing exported conversations file in {artifacts_dir}. "
            f"Expected `conversations_min.json.gz` (or `.json`) from `{BUNDLE_FILENAME}`."
        )

    entities_path = _pick_existing_or_default(artifacts_dir, "entities.json.gz", "entities.json")
    topics_path = _pick_existing_or_default(artifacts_dir, "topics.json.gz", "topics.json")
    prompts_path = _pick_existing_or_default(artifacts_dir, "prompts.jsonl.gz", "prompts.jsonl")

    return WorkspacePaths(
        root_dir=cwd,
        pipeline_dir=pipeline_dir,
        artifacts_dir=artifacts_dir,
        bundle_path=bundle_path,
        conversations_path=conversations_path,
        prompts_path=prompts_path,
        entities_path=entities_path,
        topics_path=topics_path,
        responses_path=artifacts_dir / "responses.jsonl",
        responses_gz_path=artifacts_dir / "responses.jsonl.gz",
        deferred_path=artifacts_dir / "deferred.jsonl",
        failed_path=artifacts_dir / "failed.jsonl",
        summary_path=artifacts_dir / "run_summary.json",
        results_archive_path=artifacts_dir / RESULTS_ARCHIVE_NAME,
    )


def _import_pipeline_modules(pipeline_dir: Path) -> tuple[Any, Any, Any]:
    """Import `prompt_spec`, `catalog_helpers`, and `2_generate_prompts` cleanly."""
    if str(pipeline_dir) not in sys.path:
        sys.path.insert(0, str(pipeline_dir))

    import catalog_helpers  # type: ignore[import-not-found]
    import prompt_spec  # type: ignore[import-not-found]

    gen_path = pipeline_dir / "2_generate_prompts.py"
    spec = importlib.util.spec_from_file_location("offline_step2_generate_prompts", gen_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Step 2 module from {gen_path}")
    step2_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step2_mod)
    return prompt_spec, catalog_helpers, step2_mod


def ensure_prompts_generated(
    paths: WorkspacePaths,
    *,
    force: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run Step 2 (`2_generate_prompts.py`) if `prompts.jsonl(.gz)` does not exist yet."""
    if paths.prompts_path.exists() and not force:
        return {"generated": False, "output_path": str(paths.prompts_path)}

    _, _, step2_mod = _import_pipeline_modules(paths.pipeline_dir)
    stats = step2_mod.generate_prompts_jsonl(
        input_path=paths.conversations_path,
        output_path=paths.prompts_path,
        limit=limit,
    )
    stats["generated"] = True
    return stats


# ============================================================
# GPU & Package Inspection / Installation Helpers
# ============================================================


def _get_pkg_version(pkg_name: str) -> str | None:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _version_tuple(ver_str: str | None) -> tuple[int, ...]:
    if not ver_str:
        return (0,)
    parts: list[int] = []
    for token in re.split(r"[.\-+]", ver_str):
        digits = re.match(r"^(\d+)", token)
        if not digits:
            break
        parts.append(int(digits.group(1)))
    return tuple(parts) if parts else (0,)


def inspect_environment() -> dict[str, Any]:
    """Inspect Python, GPU, VRAM, CUDA capability, and ML package versions safely."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": _get_pkg_version("torch"),
        "transformers": _get_pkg_version("transformers"),
        "vllm": _get_pkg_version("vllm"),
        "accelerate": _get_pkg_version("accelerate"),
        "huggingface_hub": _get_pkg_version("huggingface_hub"),
        "pydantic": _get_pkg_version("pydantic"),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "compute_capability": None,
    }
    if info["torch"] is not None:
        try:
            import torch

            info["cuda_available"] = bool(torch.cuda.is_available())
            if info["cuda_available"]:
                props = torch.cuda.get_device_properties(0)
                info["gpu_name"] = props.name
                info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
                cap = torch.cuda.get_device_capability(0)
                info["compute_capability"] = f"{cap[0]}.{cap[1]}"
        except Exception as exc:
            info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _find_uv_binary() -> str | None:
    for candidate in ("uv", "/root/.local/bin/uv", "/usr/local/bin/uv"):
        if os.path.sep in candidate:
            if Path(candidate).is_file():
                return candidate
        else:
            from shutil import which

            found = which(candidate)
            if found:
                return found
    return None


def ensure_gpu_dependencies(backend: str = "vllm", *, upgrade_transformers: bool = True) -> dict[str, Any]:
    """
    Install or upgrade runtime ML packages needed for Gemma 4 26B-A4B.

    Checks versions via `importlib.metadata` BEFORE importing `transformers` or `vllm`
    so newly upgraded wheels are picked up cleanly in the same kernel.
    """
    packages: list[str] = []
    tf_ver = _get_pkg_version("transformers")
    if tf_ver is None or (upgrade_transformers and _version_tuple(tf_ver) < (5, 5, 0)):
        packages.append("transformers>=5.5.0")

    if _get_pkg_version("accelerate") is None:
        packages.append("accelerate")
    if _get_pkg_version("huggingface_hub") is None:
        packages.append("huggingface_hub>=0.25.0")
    if _get_pkg_version("pydantic") is None:
        packages.append("pydantic>=2.0")

    if backend == "vllm":
        if _get_pkg_version("vllm") is None:
            packages.append("vllm>=0.19.0")
        cutlass_ver = _get_pkg_version("nvidia-cutlass-dsl")
        if cutlass_ver is None or _version_tuple(cutlass_ver) < (4, 8, 0):
            packages.append("nvidia-cutlass-dsl>=4.8.0")

    if not packages:
        return {"installed": [], "status": "already_satisfied"}

    uv_bin = _find_uv_binary()
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, *packages]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-U", *packages]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Package install command failed ({' '.join(cmd)}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    return {"installed": packages, "status": "installed", "command": " ".join(cmd)}


# ============================================================
# Thought Stripping & Extraction Validation (100% Extract-Claims Parity)
# ============================================================


def strip_gemma_thoughts(raw_text: str) -> str:
    """Remove optional Gemma 4 `<|channel>thought...<channel|>` or `<think>` blocks."""
    cleaned = GEMMA4_THOUGHT_RE.sub("", raw_text)
    cleaned = GENERIC_THINK_RE.sub("", cleaned)
    cleaned = GEMMA4_TURN_TOKENS_RE.sub("", cleaned)
    return cleaned.strip()


def _coerce_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _coerce_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def validate_and_normalize_extraction(
    raw_dict: dict[str, Any],
    prompt_spec: Any,
) -> dict[str, Any]:
    """
    Validate and normalize an extraction dict to strictly match
    `extract_claims.ConversationExtractionResult` so Step 4 (`4_restore_to_db.py`)
    always succeeds cleanly.
    """
    if not isinstance(raw_dict, dict):
        raise ValueError(f"Expected dict extraction, got {type(raw_dict).__name__}")

    required_top = ("new_entities", "new_topics", "claims")
    if not any(k in raw_dict for k in required_top):
        raise ValueError(
            f"JSON object missing expected extraction keys {required_top}: got {list(raw_dict.keys())}"
        )

    raw_entities = raw_dict.get("new_entities") or []
    raw_topics = raw_dict.get("new_topics") or []
    raw_claims = raw_dict.get("claims") or []
    if not (isinstance(raw_entities, list) and isinstance(raw_topics, list) and isinstance(raw_claims, list)):
        raise ValueError("Top-level fields `new_entities`, `new_topics`, `claims` must be JSON arrays.")

    clean_entities: list[dict[str, Any]] = []
    for ent in raw_entities:
        if not isinstance(ent, dict):
            continue
        cname = (prompt_spec.normalize_persian_text(str(ent.get("canonical_name") or "")) or "").strip()[:512]
        if not cname:
            continue
        raw_etype = ent.get("entity_type")
        etype = str(raw_etype).strip().lower()[:128] or None if raw_etype is not None else None
        desc = str(ent["description"]).strip() if ent.get("description") is not None else None
        clean_entities.append({
            "canonical_name": cname,
            "entity_type": etype,
            "description": desc,
        })

    clean_topics: list[dict[str, Any]] = []
    for topic in raw_topics:
        if not isinstance(topic, dict):
            continue
        slug = prompt_spec.normalize_topic_slug(str(topic.get("name") or ""))
        if not slug:
            continue
        desc = str(topic["description"]).strip() if topic.get("description") is not None else None
        parent_id = _coerce_int(topic.get("parent_topic_id"))
        raw_parent_name = topic.get("parent_topic_name")
        parent_name = (
            prompt_spec.normalize_topic_slug(str(raw_parent_name)) or None
            if raw_parent_name is not None
            else None
        )
        clean_topics.append({
            "name": slug,
            "description": desc,
            "parent_topic_id": parent_id,
            "parent_topic_name": parent_name,
        })

    clean_claims: list[dict[str, Any]] = []
    for claim in raw_claims:
        if not isinstance(claim, dict):
            continue
        claim_text = str(claim.get("claim_text") or "").strip()
        if not claim_text:
            continue

        ctype = str(claim.get("claim_type") or "other").strip().lower()
        if ctype not in ALLOWED_CLAIM_TYPES:
            ctype = "other"

        sentiment = str(claim.get("sentiment") or "neutral").strip().lower()
        if sentiment not in ALLOWED_SENTIMENTS:
            sentiment = "neutral"

        raw_ev = claim.get("evidence_basis")
        evidence_basis = str(raw_ev).strip() if raw_ev is not None else None

        turns: list[int] = []
        seen_turns: set[int] = set()
        raw_turns = claim.get("source_turns")
        if isinstance(raw_turns, list):
            for t in raw_turns:
                ti = _coerce_int(t)
                if ti is not None and ti > 0 and ti not in seen_turns:
                    seen_turns.add(ti)
                    turns.append(ti)

        ent_refs: list[dict[str, Any]] = []
        for ref in claim.get("entities") or []:
            if not isinstance(ref, dict):
                continue
            cname = (prompt_spec.normalize_persian_text(str(ref.get("canonical_name") or "")) or "").strip()[:512]
            if not cname:
                continue
            raw_etype = ref.get("entity_type")
            etype = str(raw_etype).strip().lower()[:128] or None if raw_etype is not None else None
            conf = prompt_spec.clamp_confidence(_coerce_float(ref.get("confidence"), 0.0))
            ent_refs.append({
                "existing_entity_id": _coerce_int(ref.get("existing_entity_id")),
                "canonical_name": cname,
                "entity_type": etype,
                "confidence": 0.0 if conf is None else conf,
            })

        topic_refs: list[dict[str, Any]] = []
        for ref in claim.get("topics") or []:
            if not isinstance(ref, dict):
                continue
            tslug = prompt_spec.normalize_topic_slug(str(ref.get("topic_name") or ""))
            if not tslug:
                continue
            conf = prompt_spec.clamp_confidence(_coerce_float(ref.get("confidence"), 0.0))
            topic_refs.append({
                "existing_topic_id": _coerce_int(ref.get("existing_topic_id")),
                "topic_name": tslug,
                "confidence": 0.0 if conf is None else conf,
            })

        clean_claims.append({
            "claim_text": claim_text,
            "claim_type": ctype,
            "evidence_basis": evidence_basis,
            "sentiment": sentiment,
            "source_turns": turns,
            "entities": ent_refs,
            "topics": topic_refs,
        })

    return {
        "new_entities": clean_entities,
        "new_topics": clean_topics,
        "claims": clean_claims,
    }


def parse_and_validate_output(raw_text: str, prompt_spec: Any) -> dict[str, Any]:
    cleaned = strip_gemma_thoughts(raw_text)
    parsed = prompt_spec.parse_model_response_payload(cleaned)
    return validate_and_normalize_extraction(parsed, prompt_spec)


# ============================================================
# Gemma 4 26B-A4B Inference Backends (vLLM + Transformers)
# ============================================================


class GemmaEngine(Protocol):
    backend_name: str
    model_id: str
    max_context_window: int

    def generate_json_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float,
        top_p: float,
        top_k: int,
        max_tokens: int,
        enable_thinking: bool,
        use_structured_outputs: bool,
    ) -> str: ...

    def close(self) -> None: ...


def _build_vllm_structured_kwargs(json_schema: dict[str, Any]) -> dict[str, Any]:
    """Build SamplingParams structured output kwargs compatibly across vLLM versions."""
    import vllm.sampling_params as sp_mod

    sp_fields = {f.name for f in dataclass_fields(sp_mod.SamplingParams)} if is_dataclass(sp_mod.SamplingParams) else set()
    params_sig = inspect.signature(sp_mod.SamplingParams)
    accepted_sp = sp_fields | set(params_sig.parameters.keys())

    so_cls = getattr(sp_mod, "StructuredOutputsParams", None)
    if so_cls is not None and "structured_outputs" in accepted_sp:
        so_fields = {f.name for f in dataclass_fields(so_cls)} if is_dataclass(so_cls) else set()
        so_kwargs: dict[str, Any] = {"json": json_schema}
        if "disable_any_whitespace" in so_fields:
            # Avoids known Gemma 4 + xgrammar infinite whitespace loop on prompts containing JSON examples.
            so_kwargs["disable_any_whitespace"] = True
        return {"structured_outputs": so_cls(**so_kwargs)}

    gd_cls = getattr(sp_mod, "GuidedDecodingParams", None)
    if gd_cls is not None and "guided_decoding" in accepted_sp:
        return {"guided_decoding": gd_cls(json=json_schema)}

    return {}


class VllmGemmaEngine:
    """High-throughput vLLM offline engine for `google/gemma-4-26B-A4B-it`."""

    backend_name = "vllm"

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        dtype: str = "bfloat16",
        max_model_len: int = 131072,
        gpu_memory_utilization: float = 0.90,
        max_num_seqs: int = 4,
    ) -> None:
        from vllm import LLM
        import vllm.sampling_params as sp_mod

        self.model_id = model_id
        self.max_context_window = max_model_len
        self._sampling_params_cls = sp_mod.SamplingParams
        self._sp_sig = inspect.signature(sp_mod.SamplingParams)
        self._sp_fields = (
            {f.name for f in dataclass_fields(sp_mod.SamplingParams)}
            if is_dataclass(sp_mod.SamplingParams)
            else set()
        )

        # Bypass FlashInfer/CuTeDSL mismatches (`FastDivmodDivisorV2`) by using Triton MoE & sampler.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

        # Keep kv_cache_dtype="auto" (BF16) and avoid speculative decoding to prevent
        # Gemma 4 hybrid sliding/global attention KV-cache layout mismatches.
        llm_kwargs: dict[str, Any] = {
            "model": model_id,
            "dtype": dtype,
            "tensor_parallel_size": 1,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enable_prefix_caching": True,
            "max_num_seqs": max_num_seqs,
            "trust_remote_code": False,
            "kernel_config": {
                "moe_backend": "triton",
                "enable_flashinfer_autotune": False,
                "enable_cutedsl_warmup": False,
            },
        }
        try:
            from vllm.engine.arg_utils import EngineArgs

            ea_fields = {f.name for f in dataclass_fields(EngineArgs)} if is_dataclass(EngineArgs) else set(inspect.signature(EngineArgs).parameters.keys())
        except Exception:
            ea_fields = set()

        llm_sig = inspect.signature(LLM.__init__)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in llm_sig.parameters.values())
        allowed_keys = set(llm_sig.parameters.keys()) | (ea_fields if accepts_var_kw else set())
        filtered_kwargs = {k: v for k, v in llm_kwargs.items() if k in allowed_keys} if allowed_keys else llm_kwargs
        self.llm = LLM(**filtered_kwargs)

    def generate_json_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float,
        top_p: float,
        top_k: int,
        max_tokens: int,
        enable_thinking: bool,
        use_structured_outputs: bool,
    ) -> str:
        accepted = self._sp_fields | set(self._sp_sig.parameters.keys())
        sp_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "top_p" in accepted:
            sp_kwargs["top_p"] = top_p
        if "top_k" in accepted and top_k > 0:
            sp_kwargs["top_k"] = top_k

        # Only enforce JSON grammar from token 0 when thinking block is disabled.
        if use_structured_outputs and not enable_thinking:
            sp_kwargs.update(_build_vllm_structured_kwargs(json_schema))

        sampling_params = self._sampling_params_cls(**sp_kwargs)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        chat_sig = inspect.signature(self.llm.chat)
        chat_kwargs: dict[str, Any] = {
            "messages": [messages],
            "sampling_params": sampling_params,
        }
        if "use_tqdm" in chat_sig.parameters:
            chat_kwargs["use_tqdm"] = False
        if "chat_template_kwargs" in chat_sig.parameters:
            chat_kwargs["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

        outputs = self.llm.chat(**chat_kwargs)
        return outputs[0].outputs[0].text

    def close(self) -> None:
        if hasattr(self, "llm"):
            del self.llm
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class TransformersGemmaEngine:
    """Fallback Hugging Face Transformers (`>= 5.5.0`) backend for Gemma 4 26B-A4B."""

    backend_name = "transformers"

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        dtype: str = "bfloat16",
        max_model_len: int = 131072,
    ) -> None:
        import torch
        import transformers

        self.model_id = model_id
        self.max_context_window = max_model_len
        self._torch = torch

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "auto": "auto",
        }
        torch_dtype = dtype_map.get(dtype, torch.bfloat16)

        model_cls = getattr(transformers, "AutoModelForMultimodalLM", None)
        if model_cls is None:
            model_cls = transformers.AutoModelForImageTextToText

        self.processor = transformers.AutoProcessor.from_pretrained(model_id)
        load_sig = inspect.signature(model_cls.from_pretrained)
        load_kwargs: dict[str, Any] = {"device_map": "auto"}
        if "dtype" in load_sig.parameters:
            load_kwargs["dtype"] = torch_dtype
        else:
            load_kwargs["torch_dtype"] = torch_dtype

        self.model = model_cls.from_pretrained(model_id, **load_kwargs)
        self.model.eval()

    def generate_json_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float,
        top_p: float,
        top_k: int,
        max_tokens: int,
        enable_thinking: bool,
        use_structured_outputs: bool,
    ) -> str:
        del json_schema, use_structured_outputs  # Unconstrained text generation in fallback mode.
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=enable_thinking,
        ).to(self.model.device)

        input_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            if top_k > 0:
                gen_kwargs["top_k"] = top_k

        with self._torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        raw_decoded = self.processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        if hasattr(self.processor, "parse_response"):
            try:
                parsed_resp = self.processor.parse_response(raw_decoded)
                if isinstance(parsed_resp, str) and parsed_resp.strip():
                    return parsed_resp
                if isinstance(parsed_resp, dict) and parsed_resp.get("content"):
                    return str(parsed_resp["content"])
            except Exception:
                pass
        return self.processor.decode(outputs[0][input_len:], skip_special_tokens=True)

    def close(self) -> None:
        for attr in ("model", "processor"):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def unload_cached_engine() -> None:
    """Release any cached GPU engine and reclaim VRAM."""
    for engine in list(_ENGINE_CACHE.values()):
        try:
            engine.close()
        except Exception:
            pass
    _ENGINE_CACHE.clear()


def get_or_load_engine(
    *,
    backend: str = "vllm",
    model_id: str = DEFAULT_MODEL_ID,
    dtype: str = "bfloat16",
    max_model_len: int = 131072,
    gpu_memory_utilization: float = 0.90,
    max_num_seqs: int = 4,
    hf_token: str | None = None,
) -> GemmaEngine:
    """
    Load or reuse a cached Gemma 4 26B-A4B GPU engine so marimo re-runs do not
    reload 50 GB weights from disk unnecessarily.
    """
    if hf_token and hf_token.strip():
        os.environ["HF_TOKEN"] = hf_token.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token.strip()
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    cache_key = (backend, model_id, dtype, max_model_len, gpu_memory_utilization, max_num_seqs)
    if cache_key in _ENGINE_CACHE:
        return _ENGINE_CACHE[cache_key]

    # Free any different cached model before loading a new 50 GB checkpoint.
    unload_cached_engine()

    if backend == "vllm":
        engine: GemmaEngine = VllmGemmaEngine(
            model_id=model_id,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
        )
    elif backend == "transformers":
        engine = TransformersGemmaEngine(
            model_id=model_id,
            dtype=dtype,
            max_model_len=max_model_len,
        )
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'vllm' or 'transformers'.")

    _ENGINE_CACHE[cache_key] = engine
    return engine


# ============================================================
# Sequential Step-3 Runner (Calls `get_prompt`, `create_entity`, `create_topic`)
# ============================================================


def _load_jsonl_conversation_ids(path: Path) -> set[int]:
    """Load completed conversation IDs, gracefully ignoring a truncated final line."""
    if not path.exists() or path.stat().st_size == 0:
        return set()

    ids: set[int] = set()
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("conversation_id") is not None:
                ids.add(int(obj["conversation_id"]))
    return ids


def _append_jsonl_fsync(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _is_engine_context_overflow(exc: Exception, prompt_spec: Any) -> bool:
    msg = str(exc).lower()
    if any(marker in msg for marker in prompt_spec.CONTEXT_OVERFLOW_MARKERS):
        return True
    return "longer than the maximum model length" in msg or "decoder prompt" in msg and "longer than" in msg


def _sync_extraction_to_catalog(
    extraction: dict[str, Any],
    *,
    entities_path: Path,
    topics_path: Path,
    known_entity_ids: set[int],
    known_topic_ids: set[int],
    catalog_helpers: Any,
    prompt_spec: Any,
) -> tuple[int, int]:
    """
    Update `entities.json(.gz)` and `topics.json(.gz)` via `create_entity` &
    `create_topic` in exact parity order with `extract_claims.persist_extraction_result`.
    """
    before_entities = len(known_entity_ids)
    before_topics = len(known_topic_ids)

    # 1. Explicit `new_entities`
    created_entity_keys: set[tuple[str, str]] = set()
    for ent in extraction["new_entities"]:
        created = catalog_helpers.create_entity(
            entities_path,
            canonical_name=ent["canonical_name"],
            entity_type=ent.get("entity_type"),
            description=ent.get("description"),
        )
        known_entity_ids.add(int(created["id"]))
        created_entity_keys.add((
            prompt_spec.normalize_lookup_key(created["canonical_name"]),
            prompt_spec.normalize_lookup_key(created.get("entity_type")),
        ))

    # 2. Explicit `new_topics` (Pass 1: nodes, Pass 2: parent links)
    for topic in extraction["new_topics"]:
        created = catalog_helpers.create_topic(
            topics_path,
            name=topic["name"],
            description=topic.get("description"),
        )
        known_topic_ids.add(int(created["id"]))

    for topic in extraction["new_topics"]:
        if topic.get("parent_topic_id") is not None or topic.get("parent_topic_name"):
            catalog_helpers.create_topic(
                topics_path,
                name=topic["name"],
                parent_topic_id=topic.get("parent_topic_id"),
                parent_topic_name=topic.get("parent_topic_name"),
            )

    # 3. Fallback safety for any unlinked entity/topic refs inside `claims`
    for claim in extraction["claims"]:
        for ent_ref in claim["entities"]:
            eid = ent_ref.get("existing_entity_id")
            key = (
                prompt_spec.normalize_lookup_key(ent_ref["canonical_name"]),
                prompt_spec.normalize_lookup_key(ent_ref.get("entity_type")),
            )
            if (eid is None or int(eid) not in known_entity_ids) and key not in created_entity_keys:
                created = catalog_helpers.create_entity(
                    entities_path,
                    canonical_name=ent_ref["canonical_name"],
                    entity_type=ent_ref.get("entity_type"),
                    description=None,
                )
                known_entity_ids.add(int(created["id"]))
                created_entity_keys.add(key)

        for topic_ref in claim["topics"]:
            tid = topic_ref.get("existing_topic_id")
            if tid is None or int(tid) not in known_topic_ids:
                created = catalog_helpers.create_topic(
                    topics_path,
                    name=topic_ref["topic_name"],
                    description=None,
                )
                known_topic_ids.add(int(created["id"]))

    return len(known_entity_ids) - before_entities, len(known_topic_ids) - before_topics


def _load_initial_catalog_ids(path: Path, prompt_spec: Any) -> set[int]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    rows = prompt_spec.read_json_file(path)
    return {int(r["id"]) for r in rows if isinstance(r, dict) and r.get("id") is not None}


def _stream_prompts_file(
    prompts_path: Path,
    prompt_spec: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    with prompt_spec.open_text_read(prompts_path) as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("record_type") == "header":
                header = obj
            else:
                rows.append(obj)
    return header, rows


def package_results_for_local_db(paths: WorkspacePaths, summary: dict[str, Any] | None = None) -> Path:
    """
    Create a compact `results_for_local_db.tar.gz` containing compressed
    `responses.jsonl.gz`, `entities.json.gz` (or `.json`), `topics.json.gz` (or `.json`),
    and diagnostics so moving back to the local PC for Step 4 (`4_restore_to_db.py`) is minimal.
    """
    prompt_spec, _, _ = _import_pipeline_modules(paths.pipeline_dir)

    if paths.responses_path.exists():
        with open(paths.responses_path, "r", encoding="utf-8") as src_fh:
            with prompt_spec.open_text_write(paths.responses_gz_path) as dst_fh:
                for line in src_fh:
                    dst_fh.write(line)

    if summary is not None:
        prompt_spec.write_json_atomic(paths.summary_path, summary, minified=False)

    files_to_pack: list[tuple[Path, str]] = []
    if paths.responses_gz_path.exists():
        files_to_pack.append((paths.responses_gz_path, paths.responses_gz_path.name))
    elif paths.responses_path.exists():
        files_to_pack.append((paths.responses_path, paths.responses_path.name))

    for optional_path in (
        paths.entities_path,
        paths.topics_path,
        paths.deferred_path,
        paths.failed_path,
        paths.summary_path,
    ):
        if optional_path.exists() and optional_path.stat().st_size > 0:
            files_to_pack.append((optional_path, optional_path.name))

    tmp_archive = paths.results_archive_path.with_name(f".{paths.results_archive_path.name}.{os.getpid()}.tmp")
    try:
        with tarfile.open(tmp_archive, "w:gz") as tf:
            for src_path, arcname in files_to_pack:
                tf.add(src_path, arcname=arcname)
        os.replace(tmp_archive, paths.results_archive_path)
    finally:
        if tmp_archive.exists():
            try:
                tmp_archive.unlink()
            except OSError:
                pass

    return paths.results_archive_path


def run_extraction_pipeline(
    paths: WorkspacePaths,
    engine: GemmaEngine,
    *,
    temperature: float = 0.1,
    top_p: float = 0.95,
    top_k: int = 64,
    max_tokens: int = 4096,
    enable_thinking: bool = False,
    use_structured_outputs: bool = True,
    context_headroom_ratio: float = 0.10,
    limit: int | None = None,
    max_runtime_minutes: float | None = 660.0,
    retry_deferred: bool = False,
    retry_failed: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Execute Step 3 sequentially (`concurrency = 1`) across pending conversations.

    Calls `catalog_helpers.get_prompt`, `catalog_helpers.create_entity`, and
    `catalog_helpers.create_topic` after every conversation and persists results
    atomically to `responses.jsonl` + catalog files.
    """
    ensure_prompts_generated(paths)
    prompt_spec, catalog_helpers, _ = _import_pipeline_modules(paths.pipeline_dir)

    header, all_rows = _stream_prompts_file(paths.prompts_path, prompt_spec)
    json_schema = header.get("json_schema") or prompt_spec.EXTRACTION_JSON_SCHEMA
    response_format = header.get("response_format") or prompt_spec.build_response_format_dict()

    completed_ids = _load_jsonl_conversation_ids(paths.responses_path)
    deferred_ids = set() if retry_deferred else _load_jsonl_conversation_ids(paths.deferred_path)
    failed_ids = set() if retry_failed else _load_jsonl_conversation_ids(paths.failed_path)
    skip_ids = completed_ids | deferred_ids | failed_ids

    pending_rows = [r for r in all_rows if int(r["conversation_id"]) not in skip_ids]
    if limit is not None and limit > 0:
        pending_rows = pending_rows[:limit]

    known_entity_ids = _load_initial_catalog_ids(paths.entities_path, prompt_spec)
    known_topic_ids = _load_initial_catalog_ids(paths.topics_path, prompt_spec)

    effective_prompt_limit = prompt_spec.compute_effective_prompt_limit(
        max_context_window=engine.max_context_window,
        max_tokens=max_tokens,
        reserve_output_tokens=max_tokens,
        headroom_ratio=context_headroom_ratio,
    )

    stats: dict[str, Any] = {
        "model_id": engine.model_id,
        "backend": engine.backend_name,
        "total_conversations": len(all_rows),
        "already_completed_before_run": len(completed_ids),
        "target_in_this_run": len(pending_rows),
        "processed_in_this_run": 0,
        "succeeded": 0,
        "deferred": 0,
        "failed": 0,
        "claims_extracted": 0,
        "entities_total": len(known_entity_ids),
        "topics_total": len(known_topic_ids),
        "stopped_for_time_budget": False,
        "elapsed_seconds": 0.0,
    }

    start_ts = time.monotonic()
    deadline_ts = (
        start_ts + max_runtime_minutes * 60.0
        if max_runtime_minutes is not None and max_runtime_minutes > 0
        else None
    )

    for idx, row in enumerate(pending_rows, 1):
        if deadline_ts is not None and time.monotonic() >= deadline_ts:
            stats["stopped_for_time_budget"] = True
            break

        conv_id = int(row["conversation_id"])

        # Step 3a: Inject latest accumulated entities & topics via `get_prompt`.
        filled = catalog_helpers.get_prompt(row, paths.entities_path, paths.topics_path)
        system_prompt = str(filled["system_prompt"])
        user_prompt = str(filled["user_prompt"])

        payload_for_estimate = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": response_format,
        }
        est_tokens = prompt_spec.estimate_payload_tokens(payload_for_estimate)

        if effective_prompt_limit is not None and est_tokens > effective_prompt_limit:
            _append_jsonl_fsync(
                paths.deferred_path,
                {
                    "conversation_id": conv_id,
                    "estimated_tokens": est_tokens,
                    "effective_prompt_limit": effective_prompt_limit,
                    "reason": "estimated_tokens_exceeded_limit",
                },
            )
            stats["deferred"] += 1
            stats["processed_in_this_run"] += 1
        else:
            extraction: dict[str, Any] | None = None
            last_error: Exception | None = None

            # Attempt 1 (schema-constrained when enabled & thinking=False);
            # Attempt 2 (unconstrained fallback if schema/parse tripped an edge case).
            attempts = [(use_structured_outputs, temperature), (False, max(0.1, temperature))]
            if not use_structured_outputs or enable_thinking:
                attempts = [(False, temperature), (False, max(0.2, temperature))]

            context_overflow = False
            for attempt_structured, attempt_temp in attempts:
                try:
                    raw_output = engine.generate_json_text(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        json_schema=json_schema,
                        temperature=attempt_temp,
                        top_p=top_p,
                        top_k=top_k,
                        max_tokens=max_tokens,
                        enable_thinking=enable_thinking,
                        use_structured_outputs=attempt_structured,
                    )
                    extraction = parse_and_validate_output(raw_output, prompt_spec)
                    break
                except Exception as exc:
                    last_error = exc
                    if _is_engine_context_overflow(exc, prompt_spec):
                        context_overflow = True
                        break

            if context_overflow:
                _append_jsonl_fsync(
                    paths.deferred_path,
                    {
                        "conversation_id": conv_id,
                        "estimated_tokens": est_tokens,
                        "reason": f"engine_context_overflow: {last_error}",
                    },
                )
                stats["deferred"] += 1
            elif extraction is None:
                _append_jsonl_fsync(
                    paths.failed_path,
                    {
                        "conversation_id": conv_id,
                        "error": f"{type(last_error).__name__}: {last_error}",
                    },
                )
                stats["failed"] += 1
            else:
                # Step 3b & 3c: Update catalogs FIRST (via `create_entity` & `create_topic`),
                # then commit response line to `responses.jsonl`.
                _sync_extraction_to_catalog(
                    extraction,
                    entities_path=paths.entities_path,
                    topics_path=paths.topics_path,
                    known_entity_ids=known_entity_ids,
                    known_topic_ids=known_topic_ids,
                    catalog_helpers=catalog_helpers,
                    prompt_spec=prompt_spec,
                )
                _append_jsonl_fsync(
                    paths.responses_path,
                    {"conversation_id": conv_id, "response": extraction},
                )
                stats["succeeded"] += 1
                stats["claims_extracted"] += len(extraction["claims"])

            stats["processed_in_this_run"] += 1

        stats["entities_total"] = len(known_entity_ids)
        stats["topics_total"] = len(known_topic_ids)
        stats["elapsed_seconds"] = round(time.monotonic() - start_ts, 2)
        stats["completed_total"] = stats["already_completed_before_run"] + stats["succeeded"]
        stats["last_conversation_id"] = conv_id
        stats["last_estimated_tokens"] = est_tokens
        stats["current_index"] = idx

        if progress_callback is not None:
            progress_callback(dict(stats))

    stats["elapsed_seconds"] = round(time.monotonic() - start_ts, 2)
    stats["completed_total"] = stats["already_completed_before_run"] + stats["succeeded"]
    package_results_for_local_db(paths, summary=stats)
    return stats


# ============================================================
# Standalone CLI Entrypoint
# ============================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Gemma 4 26B-A4B sequentially on offline gpu_transfer_bundle artifacts."
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Directory containing gpu_transfer_bundle.tar.gz or offline_pipeline/.")
    parser.add_argument("--backend", choices=("vllm", "transformers"), default="vllm", help="Inference backend (default: vllm).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help=f"Hugging Face model ID (default: {DEFAULT_MODEL_ID}).")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Model weights dtype (default: bfloat16).")
    parser.add_argument("--max-model-len", type=int, default=131072, help="Max context window (default: 131072).")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="vLLM GPU memory fraction (default: 0.90).")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max generated output tokens (default: 4096).")
    parser.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature (default: 0.1).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling (default: 0.95).")
    parser.add_argument("--top-k", type=int, default=64, help="Top-k sampling (default: 64).")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable Gemma 4 internal thought channel (slower).")
    parser.add_argument("--no-structured-outputs", action="store_true", help="Disable vLLM JSON schema bitmasking.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N pending conversations.")
    parser.add_argument("--max-runtime-minutes", type=float, default=660.0, help="Graceful stop deadline in minutes (default: 660; 0=unlimited).")
    parser.add_argument("--retry-deferred", action="store_true", help="Re-attempt conversations previously saved in deferred.jsonl.")
    parser.add_argument("--retry-failed", action="store_true", help="Re-attempt conversations previously saved in failed.jsonl.")
    parser.add_argument("--install-deps", action="store_true", help="Install/upgrade required ML packages (`transformers>=5.5.0`, `vllm`, etc.) before running.")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face access token.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.install_deps:
        dep_result = ensure_gpu_dependencies(backend=args.backend)
        print(f"[DEPS] {dep_result}")

    paths = prepare_workspace(args.work_dir)
    prompt_stats = ensure_prompts_generated(paths)
    print(f"[WORKSPACE] pipeline={paths.pipeline_dir} | prompts={prompt_stats}")

    env = inspect_environment()
    print(f"[ENV] {env}")

    engine = get_or_load_engine(
        backend=args.backend,
        model_id=args.model,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        hf_token=args.hf_token,
    )

    def _cli_progress(s: dict[str, Any]) -> None:
        idx = s.get("current_index", 0)
        target = s.get("target_in_this_run", 0)
        if idx == 1 or idx % 25 == 0 or idx == target:
            elapsed = max(0.001, s["elapsed_seconds"])
            rate = s["processed_in_this_run"] / elapsed
            print(
                f"[PROGRESS] {idx}/{target} | ok={s['succeeded']} | "
                f"deferred={s['deferred']} | failed={s['failed']} | "
                f"claims={s['claims_extracted']} | entities={s['entities_total']} | "
                f"topics={s['topics_total']} | {rate:.2f} conv/s"
            )

    summary = run_extraction_pipeline(
        paths,
        engine,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        enable_thinking=args.enable_thinking,
        use_structured_outputs=not args.no_structured_outputs,
        limit=args.limit,
        max_runtime_minutes=args.max_runtime_minutes if args.max_runtime_minutes > 0 else None,
        retry_deferred=args.retry_deferred,
        retry_failed=args.retry_failed,
        progress_callback=_cli_progress,
    )
    print("\n[RUN COMPLETE]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[EXPORT ARCHIVE READY] {paths.results_archive_path}")


if __name__ == "__main__":
    main()
