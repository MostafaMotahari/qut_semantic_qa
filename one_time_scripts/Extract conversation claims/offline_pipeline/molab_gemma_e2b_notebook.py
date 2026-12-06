# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "huggingface_hub>=0.25.0",
#     "tqdm",
# ]
# ///

import marimo

__generated_with = "0.19.7"
app = marimo.App(width="medium")


@app.cell
def _():
    # Cell 1: Download prebuilt CUDA llama-server binary (from ggml-org/llama.cpp releases) & check GPU.
    import concurrent.futures
    import http.client  
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import re
    import shutil
    import signal
    import socket
    import subprocess
    import sys
    import tarfile
    import threading
    import time
    import urllib.error
    import urllib.request

    _smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    assert _smi.returncode == 0, "No CUDA GPU found! Attach RTX PRO 6000 Blackwell in Specs."
    _cuda_match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", _smi.stdout)
    _driver_cuda = (int(_cuda_match.group(1)), int(_cuda_match.group(2))) if _cuda_match else (12, 8)
    print(_smi.stdout.splitlines()[2] if len(_smi.stdout.splitlines()) > 2 else "CUDA GPU detected", f"| Driver CUDA {_driver_cuda[0]}.{_driver_cuda[1]}")

    _pkgs = []
    for _pkg in ("huggingface_hub>=0.25.0", "tqdm"):
        _mod = _pkg.split(">=")[0]
        try:
            importlib.metadata.version(_mod)
        except importlib.metadata.PackageNotFoundError:
            _pkgs.append(_pkg)
    if _pkgs:
        _uv = shutil.which("uv")
        _cmd = [_uv, "pip", "install", "--python", sys.executable, *_pkgs] if _uv else [sys.executable, "-m", "pip", "install", "-U", *_pkgs]
        subprocess.check_call(_cmd)
    from tqdm import tqdm

    LLAMA_DIR = Path("/tmp/llama_cpp_bin")
    _server_bin = next(LLAMA_DIR.rglob("llama-server"), None) if LLAMA_DIR.exists() else None

    if _server_bin is None:
        LLAMA_DIR.mkdir(parents=True, exist_ok=True)
        _req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
            headers={"User-Agent": "qut-semantic-qa"},
        )
        with urllib.request.urlopen(_req, timeout=30) as _resp:
            _releases = json.loads(_resp.read().decode("utf-8"))

        _picked_rel = None
        _cuda_assets = []
        for _rel in _releases:
            _candidates = [
                a for a in _rel.get("assets", [])
                if "bin-ubuntu-cuda-" in a["name"].lower()
                and a["name"].lower().endswith("-x64.tar.gz")
                and not a["name"].lower().startswith("cudart-")
            ]
            if _candidates:
                _picked_rel = _rel
                _cuda_assets = _candidates
                break

        assert _picked_rel and _cuda_assets, "No Ubuntu CUDA x64 release found in ggml-org/llama.cpp releases."

        def _cuda_ver_of(_name: str) -> tuple[int, int]:
            _m = re.search(r"cuda-(\d+)\.(\d+)", _name.lower())
            return (int(_m.group(1)), int(_m.group(2))) if _m else (0, 0)

        _compatible = [a for a in _cuda_assets if _cuda_ver_of(a["name"]) <= _driver_cuda]
        _picked = max(_compatible or _cuda_assets, key=lambda a: _cuda_ver_of(a["name"]))
        _picked_ver = _cuda_ver_of(_picked["name"])

        _to_download = [_picked]
        _cudart = next(
            (
                a for a in _picked_rel.get("assets", [])
                if a["name"].lower().startswith("cudart-")
                and "bin-ubuntu-cuda-" in a["name"].lower()
                and a["name"].lower().endswith("-x64.tar.gz")
                and _cuda_ver_of(a["name"]) == _picked_ver
            ),
            None,
        )
        if _cudart is not None:
            _to_download.append(_cudart)

        for _asset in _to_download:
            _tgz_path = LLAMA_DIR / _asset["name"]
            print(f"Downloading {_asset['name']} ({_picked_rel.get('tag_name')}, {_asset['size'] / 1024**2:.1f} MB)...")
            urllib.request.urlretrieve(_asset["browser_download_url"], _tgz_path)
            with tarfile.open(_tgz_path, "r:gz") as _tf:
                _tf.extractall(LLAMA_DIR, filter="data") if hasattr(tarfile, "data_filter") else _tf.extractall(LLAMA_DIR)
            _tgz_path.unlink(missing_ok=True)

        _server_bin = next(LLAMA_DIR.rglob("llama-server"), None)
        assert _server_bin is not None, f"llama-server binary not found inside {LLAMA_DIR}"
        _server_bin.chmod(0o755)

    LLAMA_SERVER_BIN = str(_server_bin)
    _so_dirs = sorted({str(_p.parent) for _p in LLAMA_DIR.rglob("*.so*")})
    LLAMA_LIB_DIR = ":".join([*_so_dirs, "/usr/local/cuda/lib64", "/usr/local/nvidia/lib64"])
    _env_check = os.environ.copy()
    _env_check["LD_LIBRARY_PATH"] = f"{LLAMA_LIB_DIR}:{_env_check.get('LD_LIBRARY_PATH', '')}"
    _ver_res = subprocess.run([LLAMA_SERVER_BIN, "--version"], env=_env_check, capture_output=True, text=True, check=False)
    assert _ver_res.returncode == 0, f"llama-server --version failed:\n{_ver_res.stdout}\n{_ver_res.stderr}"
    print("llama-server:", (_ver_res.stdout or _ver_res.stderr).strip().splitlines()[-1])
    _dev_res = subprocess.run([LLAMA_SERVER_BIN, "--list-devices"], env=_env_check, capture_output=True, text=True, check=False)
    _dev_out = (_dev_res.stdout or _dev_res.stderr).strip()
    print("Devices:\n" + _dev_out)
    if "(none)" in _dev_out or "CUDA" not in _dev_out:
        _cuda_so = next(LLAMA_DIR.rglob("libggml-cuda.so*"), None)
        _ldd = subprocess.run(["ldd", str(_cuda_so)], env=_env_check, capture_output=True, text=True, check=False).stdout if _cuda_so else ""
        raise RuntimeError(f"llama-server did not detect CUDA GPU! ldd libggml-cuda.so:\n{_ldd}")

    return (
        LLAMA_LIB_DIR,
        LLAMA_SERVER_BIN,
        Path,
        concurrent,
        http,
        json,
        os,
        re,
        signal,
        socket,
        subprocess,
        sys,
        tarfile,
        threading,
        time,
        tqdm,
        urllib,
    )


@app.cell
def _(Path, os, subprocess, sys, tarfile):
    # Cell 2: Unpack gpu_transfer_bundle.tar.gz, generate prompts.jsonl.gz, import the 3 helpers.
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
                if _m.isfile() and _dest.exists() and _dest.stat().st_size > 0:
                    if _dest.name.startswith(("entities.json", "topics.json")):
                        continue
                _tf.extract(_m, _bundle.parent, filter="data") if hasattr(tarfile, "data_filter") else _tf.extract(_m, _bundle.parent)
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
def _(LLAMA_LIB_DIR, LLAMA_SERVER_BIN, Path, json, os, signal, socket, subprocess, time, urllib):
    # Cell 3: Download Gemma 4 E2B-it (BF16, 8.67 GB) and launch llama-server tuned for max CONCURRENCY=64 speed.
    from huggingface_hub import hf_hub_download

    GGUF_REPO = "unsloth/gemma-4-E2B-it-GGUF"
    GGUF_FILE = "gemma-4-E2B-it-BF16.gguf"  # 8.67 GB full precision; or "gemma-4-E2B-it-UD-Q8_K_XL.gguf" (4.92 GB)
    CONCURRENCY = 64
    PER_SLOT_CTX = 65536
    CTX_SIZE = PER_SLOT_CTX * CONCURRENCY  # 4,194,304 shared KV pool (~32 GB q8_0 KV + 8.67 GB weights = ~42 GB / 96 GB)
    TEMPERATURE = 0.1
    MAX_TOKENS = 4096
    LIMIT = None  # Set e.g. 200 for a quick benchmark, None for all remaining conversations
    MAX_RUNTIME_MINUTES = 660  # Safe 11h checkpoint before molab's 12h session cap (None = unlimited)
    WARMUP_SEQUENTIAL = 32  # Seed core entities/topics sequentially before launching 64 workers (0 = disabled)

    _meta_file = Path("/tmp/llama_server_e2b_meta.json")

    def _is_llama_healthy(_port: int) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{_port}/health", timeout=2) as _r:
                if _r.status != 200:
                    return False
                _h = json.loads(_r.read().decode("utf-8"))
                if not isinstance(_h, dict) or _h.get("status") != "ok":
                    return False
            with urllib.request.urlopen(f"http://127.0.0.1:{_port}/v1/models", timeout=2) as _m:
                _md = json.loads(_m.read().decode("utf-8"))
                return isinstance(_md, dict) and isinstance(_md.get("data"), list)
        except Exception:
            return False

    SERVER_PORT = None
    if _meta_file.exists():
        try:
            _meta = json.loads(_meta_file.read_text(encoding="utf-8"))
            _saved_port = int(_meta["port"])
            if (
                _meta.get("concurrency") == CONCURRENCY
                and _meta.get("ctx_size") == CTX_SIZE
                and _meta.get("gguf_file") == GGUF_FILE
                and _is_llama_healthy(_saved_port)
            ):
                SERVER_PORT = _saved_port
            elif _meta.get("pid"):
                try:
                    os.kill(int(_meta["pid"]), signal.SIGTERM)
                    time.sleep(2)
                except OSError:
                    pass
        except Exception:
            pass

    # Stop any stale 26B llama-server too so VRAM is completely dedicated to E2B x64
    _old_26b_meta = Path("/tmp/llama_server_meta.json")
    if _old_26b_meta.exists():
        try:
            _old_m = json.loads(_old_26b_meta.read_text(encoding="utf-8"))
            if _old_m.get("pid"):
                os.kill(int(_old_m["pid"]), signal.SIGTERM)
                time.sleep(1)
            _old_26b_meta.unlink(missing_ok=True)
        except Exception:
            pass

    if SERVER_PORT is None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _sock:
            _sock.bind(("127.0.0.1", 0))
            SERVER_PORT = int(_sock.getsockname()[1])

        _model_dir = Path("/tmp/models")
        _model_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {GGUF_REPO}/{GGUF_FILE}...")
        _gguf_path = hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE, local_dir=str(_model_dir))
        print("GGUF ready:", _gguf_path)

        _env = os.environ.copy()
        _env["LD_LIBRARY_PATH"] = f"{LLAMA_LIB_DIR}:/usr/local/cuda/lib64:/usr/local/nvidia/lib64:{_env.get('LD_LIBRARY_PATH', '')}"
        _help_res = subprocess.run([LLAMA_SERVER_BIN, "--help"], env=_env, capture_output=True, text=True, check=False)
        _help_txt = (_help_res.stdout or "") + (_help_res.stderr or "")

        _cmd = [
            LLAMA_SERVER_BIN,
            "-m", _gguf_path,
            "--host", "127.0.0.1",
            "--port", str(SERVER_PORT),
            "-ngl", "999",
            "-c", str(CTX_SIZE),
            "-np", str(CONCURRENCY),
            "--flash-attn", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--jinja",
            "--chat-template-kwargs", '{"enable_thinking": false}',
        ]
        # High-concurrency tuning flags verified against binary --help
        if "--kv-unified" in _help_txt:
            _cmd.append("--kv-unified")
        if "--cont-batching" in _help_txt:
            _cmd.append("--cont-batching")
        if "--batch-size" in _help_txt:
            _cmd.extend(["--batch-size", "4096"])
        if "--ubatch-size" in _help_txt:
            _cmd.extend(["--ubatch-size", "2048"])
        if "--threads-http" in _help_txt:
            _cmd.extend(["--threads-http", "16"])

        _log_fh = open("/tmp/llama_server_e2b.log", "w", encoding="utf-8")
        _proc = subprocess.Popen(_cmd, env=_env, stdout=_log_fh, stderr=subprocess.STDOUT)

        for _ in range(180):
            if _is_llama_healthy(SERVER_PORT):
                break
            if _proc.poll() is not None:
                _log_tail = Path("/tmp/llama_server_e2b.log").read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(f"llama-server exited ({_proc.returncode}):\n{_log_tail}")
            time.sleep(1)
        if not _is_llama_healthy(SERVER_PORT):
            _log_tail = Path("/tmp/llama_server_e2b.log").read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"llama-server timed out on port {SERVER_PORT}:\n{_log_tail}")
        _meta_file.write_text(
            json.dumps({
                "pid": _proc.pid,
                "port": SERVER_PORT,
                "concurrency": CONCURRENCY,
                "ctx_size": CTX_SIZE,
                "gguf_file": GGUF_FILE,
            }),
            encoding="utf-8",
        )

    SERVER_HOST = "127.0.0.1"
    SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}/v1/chat/completions"
    print(f"llama-server (E2B) healthy at: {SERVER_URL} (slots={CONCURRENCY}, total_ctx={CTX_SIZE}, per_slot_ctx={PER_SLOT_CTX})")
    return (
        CONCURRENCY,
        LIMIT,
        MAX_RUNTIME_MINUTES,
        MAX_TOKENS,
        PER_SLOT_CTX,
        SERVER_HOST,
        SERVER_PORT,
        TEMPERATURE,
        WARMUP_SEQUENTIAL,
    )


@app.cell
def _(
    ARTIFACTS_DIR,
    CONCURRENCY,
    ENTITIES_PATH,
    LIMIT,
    MAX_RUNTIME_MINUTES,
    MAX_TOKENS,
    PER_SLOT_CTX,
    PROMPTS_PATH,
    SERVER_HOST,
    SERVER_PORT,
    TEMPERATURE,
    TOPICS_PATH,
    WARMUP_SEQUENTIAL,
    concurrent,
    create_entity,
    create_topic,
    get_prompt,
    http,
    json,
    os,
    prompt_spec,
    re,
    subprocess,
    threading,
    time,
    tqdm,
):
    # Cell 4: Max-speed CONCURRENCY=64 extraction + live GPU/VRAM tqdm bar + fast uncompressed catalog & HTTP keep-alive.
    RESPONSES_PATH = ARTIFACTS_DIR / "responses.jsonl"
    _deferred_path = ARTIFACTS_DIR / "deferred.jsonl"
    _failed_path = ARTIFACTS_DIR / "failed.jsonl"
    _live_entities = ARTIFACTS_DIR / "_live_entities.json"
    _live_topics = ARTIFACTS_DIR / "_live_topics.json"

    if (not RESPONSES_PATH.exists() or RESPONSES_PATH.stat().st_size == 0) and _failed_path.exists():
        _first_err = _failed_path.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
        print("Clearing stale failed.jsonl from 0-success run. Sample old error:", _first_err[0] if _first_err else "")
        _failed_path.unlink(missing_ok=True)

    _thought_re = re.compile(r"<\|channel>\s*thought\b.*?<channel\|>|<think>.*?</think>", re.DOTALL | re.IGNORECASE)
    _allowed_types = {"fact", "opinion", "experience", "recommendation", "warning", "question", "rumor", "announcement", "other"}
    _allowed_sent = {"positive", "negative", "neutral", "mixed"}

    _catalog_lock = threading.Lock()
    _io_lock = threading.Lock()
    _state_lock = threading.Lock()
    _thread_local = threading.local()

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

    def _sync_live_catalog_to_gz():
        with _catalog_lock:
            if _live_entities.exists():
                prompt_spec.write_json_atomic(ENTITIES_PATH, prompt_spec.read_json_file(_live_entities), minified=False)
            if _live_topics.exists():
                prompt_spec.write_json_atomic(TOPICS_PATH, prompt_spec.read_json_file(_live_topics), minified=False)

    # Seed fast uncompressed JSON catalogs (no gzip overhead on every prompt/entity/topic!)
    _init_ents = prompt_spec.read_json_file(ENTITIES_PATH) if ENTITIES_PATH.exists() else []
    _init_tops = prompt_spec.read_json_file(TOPICS_PATH) if TOPICS_PATH.exists() else []
    if _live_entities.exists():
        _live_e = prompt_spec.read_json_file(_live_entities)
        if len(_live_e) >= len(_init_ents):
            _init_ents = _live_e
    if _live_topics.exists():
        _live_t = prompt_spec.read_json_file(_live_topics)
        if len(_live_t) >= len(_init_tops):
            _init_tops = _live_t
    prompt_spec.write_json_atomic(_live_entities, _init_ents, minified=True)
    prompt_spec.write_json_atomic(_live_topics, _init_tops, minified=True)

    _known_entity_ids = {int(_x["id"]) for _x in _init_ents}
    _known_topic_ids = {int(_x["id"]) for _x in _init_tops}
    _ent_key_to_entry = {
        (prompt_spec.normalize_lookup_key(_x["canonical_name"]), prompt_spec.normalize_lookup_key(_x.get("entity_type"))): _x
        for _x in _init_ents
    }
    _top_slug_to_entry = {
        prompt_spec.normalize_topic_slug(str(_x["name"])): _x
        for _x in _init_tops
    }

    _resp_fh = open(RESPONSES_PATH, "a", encoding="utf-8", buffering=65536)
    _write_counter = {"n": 0}

    def _append_response_fast(_rec):
        _line = json.dumps(_rec, ensure_ascii=False, separators=(",", ":")) + "\n"
        with _io_lock:
            _resp_fh.write(_line)
            _resp_fh.flush()
            _write_counter["n"] += 1
            if _write_counter["n"] % 100 == 0:
                os.fsync(_resp_fh.fileno())

    def _append_diag_jsonl(_path, _rec):
        _line = json.dumps(_rec, ensure_ascii=False, separators=(",", ":")) + "\n"
        with _io_lock:
            with open(_path, "a", encoding="utf-8") as _fh:
                _fh.write(_line)
                _fh.flush()

    def _get_http_conn():
        _conn = getattr(_thread_local, "conn", None)
        if _conn is None:
            _conn = http.client.HTTPConnection(SERVER_HOST, SERVER_PORT, timeout=600)
            _thread_local.conn = _conn
        return _conn

    def _post_chat(_payload):
        _body_bytes = json.dumps(_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        _headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        for _attempt in range(2):
            _conn = _get_http_conn()
            try:
                _conn.request("POST", "/v1/chat/completions", body=_body_bytes, headers=_headers)
                _resp = _conn.getresponse()
                _raw = _resp.read().decode("utf-8", errors="replace")
                if _resp.status == 200:
                    return json.loads(_raw)
                if prompt_spec.is_context_length_error(_resp.status, _raw):
                    raise ValueError(f"CONTEXT_OVERFLOW:{_resp.status}:{_raw[:300]}")
                raise RuntimeError(f"HTTP {_resp.status}: {_raw[:400]}")
            except (http.client.HTTPException, ConnectionError, BrokenPipeError, OSError):
                try:
                    _conn.close()
                except Exception:
                    pass
                _thread_local.conn = None
                if _attempt == 1:
                    raise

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

    def _sync_catalog_and_canonicalize(_extraction):
        with _catalog_lock:
            _dedup_new_entities = []
            _seen_new_eids = set()
            for _e in _extraction["new_entities"]:
                _ce = create_entity(_live_entities, _e["canonical_name"], _e["entity_type"], _e["description"])
                _eid = int(_ce["id"])
                _ekey = (
                    prompt_spec.normalize_lookup_key(_ce["canonical_name"]),
                    prompt_spec.normalize_lookup_key(_ce.get("entity_type")),
                )
                _ent_key_to_entry[_ekey] = _ce
                if _eid not in _known_entity_ids and _eid not in _seen_new_eids:
                    _seen_new_eids.add(_eid)
                    _dedup_new_entities.append({
                        "canonical_name": _ce["canonical_name"],
                        "entity_type": _ce.get("entity_type"),
                        "description": _ce.get("description"),
                    })
                _known_entity_ids.add(_eid)

            _dedup_new_topics = []
            _newly_created_tids = set()
            for _t in _extraction["new_topics"]:
                _ct = create_topic(_live_topics, _t["name"], _t["description"])
                _tid = int(_ct["id"])
                if _tid not in _known_topic_ids:
                    _newly_created_tids.add(_tid)
                _known_topic_ids.add(_tid)
                _top_slug_to_entry[_ct["name"]] = _ct

            _seen_new_tids = set()
            for _t in _extraction["new_topics"]:
                _ct = (
                    create_topic(
                        _live_topics,
                        _t["name"],
                        parent_topic_id=_t["parent_topic_id"],
                        parent_topic_name=_t["parent_topic_name"],
                    )
                    if (_t["parent_topic_id"] is not None or _t["parent_topic_name"])
                    else _top_slug_to_entry.get(_t["name"])
                )
                if _ct is not None:
                    _tid = int(_ct["id"])
                    _top_slug_to_entry[_ct["name"]] = _ct
                    if _tid in _newly_created_tids and _tid not in _seen_new_tids:
                        _seen_new_tids.add(_tid)
                        _dedup_new_topics.append({
                            "name": _ct["name"],
                            "description": _ct.get("description"),
                            "parent_topic_id": _ct.get("parent_id"),
                            "parent_topic_name": None,
                        })

            for _c in _extraction["claims"]:
                for _r in _c["entities"]:
                    _ekey = (
                        prompt_spec.normalize_lookup_key(_r["canonical_name"]),
                        prompt_spec.normalize_lookup_key(_r["entity_type"]),
                    )
                    if _ekey in _ent_key_to_entry:
                        _ce = _ent_key_to_entry[_ekey]
                    elif _r["existing_entity_id"] is not None and _r["existing_entity_id"] in _known_entity_ids:
                        _ce = None
                    else:
                        _ce = create_entity(_live_entities, _r["canonical_name"], _r["entity_type"], None)
                        _known_entity_ids.add(int(_ce["id"]))
                        _ent_key_to_entry[_ekey] = _ce
                    if _ce is not None:
                        _r["existing_entity_id"] = int(_ce["id"])
                        _r["canonical_name"] = _ce["canonical_name"]
                        _r["entity_type"] = _ce.get("entity_type")

                for _r in _c["topics"]:
                    _tslug = _r["topic_name"]
                    if _tslug in _top_slug_to_entry:
                        _ct = _top_slug_to_entry[_tslug]
                    elif _r["existing_topic_id"] is not None and _r["existing_topic_id"] in _known_topic_ids:
                        _ct = None
                    else:
                        _ct = create_topic(_live_topics, _tslug, None)
                        _known_topic_ids.add(int(_ct["id"]))
                        _top_slug_to_entry[_ct["name"]] = _ct
                    if _ct is not None:
                        _r["existing_topic_id"] = int(_ct["id"])
                        _r["topic_name"] = _ct["name"]

            _extraction["new_entities"] = _dedup_new_entities
            _extraction["new_topics"] = _dedup_new_topics
            return len(_known_entity_ids), len(_known_topic_ids)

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

    _response_format = _header.get("response_format") or prompt_spec.build_response_format_dict()
    _prompt_limit = prompt_spec.compute_effective_prompt_limit(PER_SLOT_CTX, MAX_TOKENS, MAX_TOKENS, 0.10)

    _done_ids = _read_ids(RESPONSES_PATH) | _read_ids(_deferred_path) | _read_ids(_failed_path)
    _pending = [_r for _r in _rows if int(_r["conversation_id"]) not in _done_ids]
    if LIMIT:
        _pending = _pending[:LIMIT]

    _t0 = time.monotonic()
    _deadline = _t0 + MAX_RUNTIME_MINUTES * 60 if MAX_RUNTIME_MINUTES else None
    _counts = {"ok": 0, "deferred": 0, "failed": 0, "last_err": None}

    def _process_one(_row):
        _cid = int(_row["conversation_id"])
        _filled = get_prompt(_row, _live_entities, _live_topics)
        _messages = [
            {"role": "system", "content": _filled["system_prompt"]},
            {"role": "user", "content": _filled["user_prompt"]},
        ]
        _est_tokens = prompt_spec.estimate_payload_tokens({"messages": _messages, "response_format": _response_format})
        if _prompt_limit and _est_tokens > _prompt_limit:
            _append_diag_jsonl(_deferred_path, {"conversation_id": _cid, "estimated_tokens": _est_tokens})
            return "deferred", None, len(_known_entity_ids), len(_known_topic_ids)

        _extraction = None
        _last_err = None
        for _use_schema in (True, False):
            _payload = {
                "model": "gemma-4-E2B-it",
                "messages": _messages,
                "temperature": TEMPERATURE if _use_schema else max(0.1, TEMPERATURE),
                "top_p": 0.95,
                "top_k": 64,
                "max_tokens": MAX_TOKENS,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if _use_schema:
                _payload["response_format"] = _response_format
            try:
                _resp_json = _post_chat(_payload)
                _content = _resp_json["choices"][0]["message"]["content"]
                _raw_text = _thought_re.sub("", str(_content or "")).strip()
                _extraction = _normalize_extraction(prompt_spec.parse_model_response_payload(_raw_text))
                break
            except Exception as _exc:
                _last_err = _exc
                if str(_exc).startswith("CONTEXT_OVERFLOW:") or any(_m in str(_exc).lower() for _m in prompt_spec.CONTEXT_OVERFLOW_MARKERS):
                    _append_diag_jsonl(_deferred_path, {"conversation_id": _cid, "error": str(_exc)})
                    return "deferred", None, len(_known_entity_ids), len(_known_topic_ids)

        if _extraction is None:
            _append_diag_jsonl(_failed_path, {"conversation_id": _cid, "error": repr(_last_err)})
            return "failed", _last_err, len(_known_entity_ids), len(_known_topic_ids)

        _ents_n, _tops_n = _sync_catalog_and_canonicalize(_extraction)
        _append_response_fast({"conversation_id": _cid, "response": _extraction})
        return "ok", None, _ents_n, _tops_n

    _warmup_n = WARMUP_SEQUENTIAL if (len(_done_ids) == 0 and len(_pending) > 100 and CONCURRENCY > 1) else 0
    _warmup_rows = _pending[:_warmup_n]
    _parallel_rows = _pending[_warmup_n:]

    print(
        f"Starting E2B extraction: {len(_pending)} pending (skipping {len(_done_ids)} done) | "
        f"warmup_seq={len(_warmup_rows)} | concurrency={CONCURRENCY}"
    )

    _pbar = tqdm(total=len(_pending), position=0, desc=f"Gemma E2B (x{CONCURRENCY})", unit="conv", mininterval=0.5)
    _gpu_bar = tqdm(total=0, position=1, bar_format="{desc}", leave=True)
    _gpu_stop = threading.Event()

    def _poll_gpu():
        _cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
        while not _gpu_stop.is_set():
            try:
                _out = subprocess.run(_cmd, capture_output=True, text=True, timeout=3, check=False)
                if _out.returncode == 0 and _out.stdout.strip():
                    _parts = [x.strip() for x in _out.stdout.strip().splitlines()[0].split(",")]
                    _util, _used_mb, _tot_mb, _temp, _pwr = _parts[:5]
                    _used_gb = float(_used_mb) / 1024.0
                    _tot_gb = float(_tot_mb) / 1024.0
                    _vram_pct = (float(_used_mb) / max(1.0, float(_tot_mb))) * 100.0
                    _gpu_bar.set_description_str(
                        f"GPU: {_util}% | VRAM: {_used_gb:.1f}/{_tot_gb:.1f} GB ({_vram_pct:.0f}%) | "
                        f"Temp: {_temp}°C | Power: {_pwr}W"
                    )
            except Exception:
                pass
            _gpu_stop.wait(1.0)

    _gpu_thread = threading.Thread(target=_poll_gpu, daemon=True)
    _gpu_thread.start()

    def _record_outcome(_status, _err, _ents_n, _tops_n):
        _sync_needed = False
        with _state_lock:
            _counts[_status] += 1
            if _err is not None:
                _counts["last_err"] = _err
            _pbar.update(1)
            _pbar.set_postfix(
                ok=_counts["ok"],
                deferred=_counts["deferred"],
                failed=_counts["failed"],
                ents=_ents_n,
                tops=_tops_n,
            )
            if _counts["ok"] == 0 and _counts["failed"] >= 5:
                raise RuntimeError(f"Aborting: first 5 conversations all failed! Last error: {repr(_counts['last_err'])}")
            if _counts["ok"] > 0 and _counts["ok"] % 250 == 0:
                _sync_needed = True
        if _sync_needed:
            _sync_live_catalog_to_gz()

    try:
        for _row in _warmup_rows:
            if _deadline and time.monotonic() >= _deadline:
                print(f"Reached {MAX_RUNTIME_MINUTES}m checkpoint. Re-run this cell to resume.")
                break
            _record_outcome(*_process_one(_row))

        if _parallel_rows and not (_deadline and time.monotonic() >= _deadline):
            _row_iter = iter(_parallel_rows)
            _max_in_flight = max(CONCURRENCY * 2, CONCURRENCY)
            with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as _pool:
                _in_flight = set()

                def _fill_queue():
                    while len(_in_flight) < _max_in_flight:
                        if _deadline and time.monotonic() >= _deadline:
                            break
                        _nxt = next(_row_iter, None)
                        if _nxt is None:
                            break
                        _in_flight.add(_pool.submit(_process_one, _nxt))

                _fill_queue()
                while _in_flight:
                    _done_futs, _in_flight = concurrent.futures.wait(
                        _in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for _fut in _done_futs:
                        _record_outcome(*_fut.result())
                    _fill_queue()
    finally:
        _gpu_stop.set()
        _gpu_thread.join(timeout=2)
        _pbar.close()
        _gpu_bar.close()
        with _io_lock:
            _resp_fh.flush()
            os.fsync(_resp_fh.fileno())
            _resp_fh.close()
        _sync_live_catalog_to_gz()

    print(
        f"Done! ok={_counts['ok']}, deferred={_counts['deferred']}, "
        f"failed={_counts['failed']}, ents={len(_known_entity_ids)}, tops={len(_known_topic_ids)}, "
        f"saved -> {RESPONSES_PATH}"
    )
    return (RESPONSES_PATH,)


@app.cell
def _(ARTIFACTS_DIR, ENTITIES_PATH, RESPONSES_PATH, TOPICS_PATH, prompt_spec, tarfile):
    # Cell 5: Compress & bundle outputs into results_for_local_db.tar.gz for Step 4 restore.
    assert RESPONSES_PATH.exists() and RESPONSES_PATH.stat().st_size > 0, f"No saved responses yet at {RESPONSES_PATH}"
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
