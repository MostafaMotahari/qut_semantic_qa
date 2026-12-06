# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "huggingface_hub>=0.25.0",
# ]
# ///

import marimo

__generated_with = "0.19.7"
app = marimo.App(width="medium")


@app.cell
def _():
    # Cell 1: Install/upgrade transformers>=5.5.0 + vllm if missing, check CUDA GPU.
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import re
    import shutil
    import subprocess
    import sys
    import tarfile
    import time

    def _ver(pkg: str) -> tuple[int, ...]:
        try:
            return tuple(int(x) for x in re.findall(r"\d+", importlib.metadata.version(pkg))[:3])
        except importlib.metadata.PackageNotFoundError:
            return ()

    _to_install = []
    if _ver("transformers") < (5, 5, 0):
        _to_install.append("transformers>=5.5.0")
    if not _ver("vllm"):
        _to_install.append("vllm>=0.19.0")
    if _ver("nvidia-cutlass-dsl") < (4, 8, 0):
        _to_install.append("nvidia-cutlass-dsl>=4.8.0")

    if _to_install:
        _uv = shutil.which("uv")
        _cmd = (
            [_uv, "pip", "install", "--python", sys.executable, *_to_install]
            if _uv
            else [sys.executable, "-m", "pip", "install", "-U", *_to_install]
        )
        print("Installing:", " ".join(_cmd))
        subprocess.check_call(_cmd)

    import torch

    assert torch.cuda.is_available(), "No CUDA GPU found! Attach RTX PRO 6000 Blackwell in Specs."
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")
    deps_ready = True
    return Path, deps_ready, json, os, re, subprocess, sys, tarfile, time


@app.cell
def _(Path, deps_ready, os, subprocess, sys, tarfile):
    # Cell 2: Unpack gpu_transfer_bundle.tar.gz, generate prompts.jsonl.gz, import the 3 helpers.
    assert deps_ready

    _cwd = Path.cwd().resolve()
    _bundle = next(
        (p for p in (_cwd / "gpu_transfer_bundle.tar.gz", _cwd.parent / "gpu_transfer_bundle.tar.gz") if p.is_file()),
        None,
    )
    _pipeline_dir = next(
        (p for p in (_cwd / "offline_pipeline", _cwd) if (p / "catalog_helpers.py").is_file()),
        None,
    )

    if _bundle and (
        _pipeline_dir is None
        or not (_pipeline_dir / "artifacts" / "conversations_min.json.gz").exists()
    ):
        with tarfile.open(_bundle, "r:gz") as _tf:
            for _m in _tf.getmembers():
                _dest = (_bundle.parent / _m.name).resolve()
                if not str(_dest).startswith(str(_bundle.parent.resolve()) + os.sep):
                    raise ValueError(f"Unsafe tar entry: {_m.name}")
                # Keep already-populated catalog files on resume
                if _m.isfile() and _dest.exists() and _dest.stat().st_size > 0:
                    if _dest.name.startswith(("entities.json", "topics.json")):
                        continue
                _tf.extract(_m, _bundle.parent)
        _pipeline_dir = _bundle.parent / "offline_pipeline"

    assert _pipeline_dir and (_pipeline_dir / "catalog_helpers.py").is_file(), "Upload gpu_transfer_bundle.tar.gz first."
    if str(_pipeline_dir) not in sys.path:
        sys.path.insert(0, str(_pipeline_dir))

    import prompt_spec
    from catalog_helpers import create_entity, create_topic, get_prompt

    ARTIFACTS_DIR = _pipeline_dir / "artifacts"
    _convs_path = ARTIFACTS_DIR / "conversations_min.json.gz"
    if not _convs_path.exists():
        _convs_path = ARTIFACTS_DIR / "conversations_min.json"

    ENTITIES_PATH = ARTIFACTS_DIR / "entities.json.gz"
    if not ENTITIES_PATH.exists():
        ENTITIES_PATH = ARTIFACTS_DIR / "entities.json"

    TOPICS_PATH = ARTIFACTS_DIR / "topics.json.gz"
    if not TOPICS_PATH.exists():
        TOPICS_PATH = ARTIFACTS_DIR / "topics.json"

    PROMPTS_PATH = ARTIFACTS_DIR / "prompts.jsonl.gz"
    if not PROMPTS_PATH.exists():
        subprocess.check_call([
            sys.executable,
            str(_pipeline_dir / "2_generate_prompts.py"),
            "-i", str(_convs_path),
            "-o", str(PROMPTS_PATH),
        ])

    print("Artifacts dir:", ARTIFACTS_DIR)
    print("Prompts ready:", PROMPTS_PATH)
    return (
        ARTIFACTS_DIR,
        ENTITIES_PATH,
        PROMPTS_PATH,
        TOPICS_PATH,
        create_entity,
        create_topic,
        get_prompt,
        prompt_spec,
    )


@app.cell
def _(deps_ready, os):
    # Cell 3: Build and load Gemma 4 26B-A4B into RTX PRO 6000 Blackwell VRAM.
    assert deps_ready
    # Bypass FlashInfer/CuTeDSL mismatches (`FastDivmodDivisorV2`) by using Triton MoE & sampler.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    MODEL_ID = "google/gemma-4-26B-A4B-it"
    MAX_MODEL_LEN = 131072
    TEMPERATURE = 0.1
    MAX_TOKENS = 4096
    LIMIT = None  # Set e.g. 10 for a quick test, None for all remaining conversations
    MAX_RUNTIME_MINUTES = 660  # Safe 11h checkpoint before molab's 12h session cap (None = unlimited)

    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        max_num_seqs=4,
        kernel_config={
            "moe_backend": "triton",
            "enable_flashinfer_autotune": False,
            "enable_cutedsl_warmup": False,
        },
    )
    print("Loaded model:", MODEL_ID)
    return (
        LIMIT,
        MAX_MODEL_LEN,
        MAX_RUNTIME_MINUTES,
        MAX_TOKENS,
        SamplingParams,
        StructuredOutputsParams,
        TEMPERATURE,
        llm,
    )


@app.cell
def _(
    ARTIFACTS_DIR,
    ENTITIES_PATH,
    LIMIT,
    MAX_MODEL_LEN,
    MAX_RUNTIME_MINUTES,
    MAX_TOKENS,
    PROMPTS_PATH,
    SamplingParams,
    StructuredOutputsParams,
    TEMPERATURE,
    TOPICS_PATH,
    create_entity,
    create_topic,
    get_prompt,
    json,
    llm,
    os,
    prompt_spec,
    re,
    time,
):
    # Cell 4: Run sequential extraction (concurrency=1) with crash-safe save & resume.
    from dataclasses import fields as _dc_fields, is_dataclass as _is_dc

    RESPONSES_PATH = ARTIFACTS_DIR / "responses.jsonl"
    _deferred_path = ARTIFACTS_DIR / "deferred.jsonl"
    _failed_path = ARTIFACTS_DIR / "failed.jsonl"

    _thought_re = re.compile(r"<\|channel>\s*thought\b.*?<channel\|>|<think>.*?</think>", re.DOTALL | re.IGNORECASE)
    _allowed_types = {"fact", "opinion", "experience", "recommendation", "warning", "question", "rumor", "announcement", "other"}
    _allowed_sent = {"positive", "negative", "neutral", "mixed"}

    def _read_ids(_path):
        if not _path.exists():
            return set()
        _ids = set()
        with open(_path, "r", encoding="utf-8") as _fh:
            for _line in _fh:
                _line = _line.strip()
                if not _line:
                    continue
                try:
                    _obj = json.loads(_line)
                    if isinstance(_obj, dict) and _obj.get("conversation_id") is not None:
                        _ids.add(int(_obj["conversation_id"]))
                except json.JSONDecodeError:
                    continue
        return _ids

    def _append_jsonl(_path, _rec):
        with open(_path, "a", encoding="utf-8") as _fh:
            _fh.write(json.dumps(_rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            _fh.flush()
            os.fsync(_fh.fileno())

    def _normalize_extraction(_raw):
        if not isinstance(_raw, dict):
            raise ValueError("Expected JSON object")
        _ents = []
        for _e in _raw.get("new_entities") or []:
            if isinstance(_e, dict):
                _name = (prompt_spec.normalize_persian_text(str(_e.get("canonical_name") or "")) or "").strip()[:512]
                if _name:
                    _et = str(_e["entity_type"]).strip().lower()[:128] or None if _e.get("entity_type") is not None else None
                    _ents.append({"canonical_name": _name, "entity_type": _et, "description": _e.get("description")})
        _tops = []
        for _t in _raw.get("new_topics") or []:
            if isinstance(_t, dict):
                _slug = prompt_spec.normalize_topic_slug(str(_t.get("name") or ""))
                if _slug:
                    _pid = int(_t["parent_topic_id"]) if isinstance(_t.get("parent_topic_id"), int) else None
                    _pname = prompt_spec.normalize_topic_slug(str(_t["parent_topic_name"])) or None if _t.get("parent_topic_name") else None
                    _tops.append({"name": _slug, "description": _t.get("description"), "parent_topic_id": _pid, "parent_topic_name": _pname})
        _claims = []
        for _c in _raw.get("claims") or []:
            if not isinstance(_c, dict):
                continue
            _ctext = str(_c.get("claim_text") or "").strip()
            if not _ctext:
                continue
            _ctype = str(_c.get("claim_type") or "other").strip().lower()
            _ctype = _ctype if _ctype in _allowed_types else "other"
            _sent = str(_c.get("sentiment") or "neutral").strip().lower()
            _sent = _sent if _sent in _allowed_sent else "neutral"
            _turns = []
            for _tv in _c.get("source_turns") or []:
                try:
                    _ti = int(_tv)
                    if _ti > 0 and _ti not in _turns:
                        _turns.append(_ti)
                except (TypeError, ValueError):
                    pass
            _ce = []
            for _r in _c.get("entities") or []:
                if isinstance(_r, dict):
                    _cname = (prompt_spec.normalize_persian_text(str(_r.get("canonical_name") or "")) or "").strip()[:512]
                    if _cname:
                        _et = str(_r["entity_type"]).strip().lower()[:128] or None if _r.get("entity_type") is not None else None
                        _eid = int(_r["existing_entity_id"]) if isinstance(_r.get("existing_entity_id"), int) else None
                        _conf = prompt_spec.clamp_confidence(float(_r.get("confidence", 0.0))) or 0.0
                        _ce.append({"existing_entity_id": _eid, "canonical_name": _cname, "entity_type": _et, "confidence": _conf})
            _ct = []
            for _r in _c.get("topics") or []:
                if isinstance(_r, dict):
                    _tslug = prompt_spec.normalize_topic_slug(str(_r.get("topic_name") or ""))
                    if _tslug:
                        _tid = int(_r["existing_topic_id"]) if isinstance(_r.get("existing_topic_id"), int) else None
                        _conf = prompt_spec.clamp_confidence(float(_r.get("confidence", 0.0))) or 0.0
                        _ct.append({"existing_topic_id": _tid, "topic_name": _tslug, "confidence": _conf})
            _claims.append({
                "claim_text": _ctext,
                "claim_type": _ctype,
                "evidence_basis": _c.get("evidence_basis"),
                "sentiment": _sent,
                "source_turns": _turns,
                "entities": _ce,
                "topics": _ct,
            })
        return {"new_entities": _ents, "new_topics": _tops, "claims": _claims}

    _header, _rows = {}, []
    with prompt_spec.open_text_read(PROMPTS_PATH) as _fh:
        for _line in _fh:
            _line = _line.strip()
            if not _line:
                continue
            _obj = json.loads(_line)
            if _obj.get("record_type") == "header":
                _header = _obj
            else:
                _rows.append(_obj)

    _json_schema = _header.get("json_schema") or prompt_spec.EXTRACTION_JSON_SCHEMA
    _response_format = _header.get("response_format") or prompt_spec.build_response_format_dict()
    _prompt_limit = prompt_spec.compute_effective_prompt_limit(MAX_MODEL_LEN, MAX_TOKENS, MAX_TOKENS, 0.10)

    _done_ids = _read_ids(RESPONSES_PATH) | _read_ids(_deferred_path) | _read_ids(_failed_path)
    _pending = [_r for _r in _rows if int(_r["conversation_id"]) not in _done_ids]
    if LIMIT:
        _pending = _pending[:LIMIT]

    _known_entity_ids = {int(_x["id"]) for _x in prompt_spec.read_json_file(ENTITIES_PATH)}
    _known_topic_ids = {int(_x["id"]) for _x in prompt_spec.read_json_file(TOPICS_PATH)}

    _so_kwargs = {"json": _json_schema}
    if _is_dc(StructuredOutputsParams) and "disable_any_whitespace" in {f.name for f in _dc_fields(StructuredOutputsParams)}:
        _so_kwargs["disable_any_whitespace"] = True

    _sp_strict = SamplingParams(
        temperature=TEMPERATURE,
        top_p=0.95,
        top_k=64,
        max_tokens=MAX_TOKENS,
        structured_outputs=StructuredOutputsParams(**_so_kwargs),
    )
    _sp_plain = SamplingParams(temperature=max(0.1, TEMPERATURE), top_p=0.95, top_k=64, max_tokens=MAX_TOKENS)

    _t0 = time.monotonic()
    _deadline = _t0 + MAX_RUNTIME_MINUTES * 60 if MAX_RUNTIME_MINUTES else None
    _ok = _deferred = _failed = 0

    print(f"Starting sequential extraction: {len(_pending)} pending (skipping {len(_done_ids)} done)")
    for _idx, _row in enumerate(_pending, 1):
        if _deadline and time.monotonic() >= _deadline:
            print(f"Reached {MAX_RUNTIME_MINUTES}m checkpoint. Re-run this cell to resume.")
            break

        _cid = int(_row["conversation_id"])
        _filled = get_prompt(_row, ENTITIES_PATH, TOPICS_PATH)
        _messages = [
            {"role": "system", "content": _filled["system_prompt"]},
            {"role": "user", "content": _filled["user_prompt"]},
        ]
        _est_tokens = prompt_spec.estimate_payload_tokens({"messages": _messages, "response_format": _response_format})
        if _prompt_limit and _est_tokens > _prompt_limit:
            _append_jsonl(_deferred_path, {"conversation_id": _cid, "estimated_tokens": _est_tokens})
            _deferred += 1
            continue

        _extraction = None
        _last_err = None
        for _sp in (_sp_strict, _sp_plain):
            try:
                _out = llm.chat([_messages], sampling_params=_sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
                _raw_text = _thought_re.sub("", _out[0].outputs[0].text).strip()
                _extraction = _normalize_extraction(prompt_spec.parse_model_response_payload(_raw_text))
                break
            except Exception as _exc:
                _last_err = _exc
                if any(_m in str(_exc).lower() for _m in prompt_spec.CONTEXT_OVERFLOW_MARKERS):
                    _append_jsonl(_deferred_path, {"conversation_id": _cid, "error": str(_exc)})
                    _deferred += 1
                    _extraction = "DEFERRED"
                    break

        if _extraction == "DEFERRED":
            continue
        if _extraction is None:
            _append_jsonl(_failed_path, {"conversation_id": _cid, "error": repr(_last_err)})
            _failed += 1
            continue

        # Update entities.json.gz & topics.json.gz via create_entity / create_topic
        _created_keys = set()
        for _e in _extraction["new_entities"]:
            _ce = create_entity(ENTITIES_PATH, _e["canonical_name"], _e["entity_type"], _e["description"])
            _known_entity_ids.add(int(_ce["id"]))
            _created_keys.add((prompt_spec.normalize_lookup_key(_ce["canonical_name"]), prompt_spec.normalize_lookup_key(_ce.get("entity_type"))))

        for _t in _extraction["new_topics"]:
            _ct = create_topic(TOPICS_PATH, _t["name"], _t["description"])
            _known_topic_ids.add(int(_ct["id"]))
        for _t in _extraction["new_topics"]:
            if _t["parent_topic_id"] is not None or _t["parent_topic_name"]:
                create_topic(TOPICS_PATH, _t["name"], parent_topic_id=_t["parent_topic_id"], parent_topic_name=_t["parent_topic_name"])

        for _c in _extraction["claims"]:
            for _r in _c["entities"]:
                _key = (prompt_spec.normalize_lookup_key(_r["canonical_name"]), prompt_spec.normalize_lookup_key(_r["entity_type"]))
                if (_r["existing_entity_id"] is None or _r["existing_entity_id"] not in _known_entity_ids) and _key not in _created_keys:
                    _ce = create_entity(ENTITIES_PATH, _r["canonical_name"], _r["entity_type"], None)
                    _known_entity_ids.add(int(_ce["id"]))
                    _created_keys.add(_key)
            for _r in _c["topics"]:
                if _r["existing_topic_id"] is None or _r["existing_topic_id"] not in _known_topic_ids:
                    _ct = create_topic(TOPICS_PATH, _r["topic_name"], None)
                    _known_topic_ids.add(int(_ct["id"]))

        _append_jsonl(RESPONSES_PATH, {"conversation_id": _cid, "response": _extraction})
        _ok += 1

        if _idx == 1 or _idx % 25 == 0 or _idx == len(_pending):
            _dt = max(0.01, time.monotonic() - _t0)
            print(f"[{_idx}/{len(_pending)}] ok={_ok} deferred={_deferred} failed={_failed} | ents={len(_known_entity_ids)} tops={len(_known_topic_ids)} | {_idx/_dt:.2f} conv/s")

    print(f"Done! ok={_ok}, deferred={_deferred}, failed={_failed}, saved -> {RESPONSES_PATH}")
    return (RESPONSES_PATH,)


@app.cell
def _(ARTIFACTS_DIR, ENTITIES_PATH, RESPONSES_PATH, TOPICS_PATH, prompt_spec, tarfile):
    # Cell 5: Compress & bundle outputs into results_for_local_db.tar.gz for Step 4 restore.
    _responses_gz = ARTIFACTS_DIR / "responses.jsonl.gz"
    _archive_path = ARTIFACTS_DIR / "results_for_local_db.tar.gz"

    with open(RESPONSES_PATH, "r", encoding="utf-8") as _src, prompt_spec.open_text_write(_responses_gz) as _dst:
        for _line in _src:
            _dst.write(_line)

    with tarfile.open(_archive_path, "w:gz") as _tf:
        for _p in (_responses_gz, ENTITIES_PATH, TOPICS_PATH, ARTIFACTS_DIR / "deferred.jsonl", ARTIFACTS_DIR / "failed.jsonl"):
            if _p.exists() and _p.stat().st_size > 0:
                _tf.add(_p, arcname=_p.name)

    print(f"Ready to download: {_archive_path} ({_archive_path.stat().st_size / 1024**2:.2f} MB)")
    return


if __name__ == "__main__":
    app.run()
