import marimo

__generated_with = "0.13.15"
app = marimo.App(width="full")


@app.cell
def _():
    """Cell 1: Environment, GPU verification, Python deps, and CUDA llama-server binary."""
    import collections
    import concurrent.futures
    import gzip
    import http.client
    import importlib.util as _ilu
    import json
    import os
    import re
    import shutil
    import socket
    import subprocess
    import sys
    import tarfile
    import threading
    import time
    import urllib.request
    from pathlib import Path

    print("=== Environment & GPU check ===")
    _nvsmi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if _nvsmi.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {_nvsmi.stderr.strip()}")
    print("GPU:", _nvsmi.stdout.strip())

    _nvsmi_banner = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    _cuda_match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", _nvsmi_banner.stdout or "")
    _driver_cuda = (int(_cuda_match.group(1)), int(_cuda_match.group(2))) if _cuda_match else (12, 8)
    print(f"Driver CUDA: {_driver_cuda[0]}.{_driver_cuda[1]}")

    # Locate workspace containing gpu_transfer_bundle.tar.gz
    _cwd = Path.cwd().resolve()
    _candidates = [
        _cwd,
        _cwd.parent,
        Path("/marimo"),
        Path("/content"),
        Path("/root"),
    ]
    WORKSPACE_ROOT = next(
        (_d for _d in _candidates if (_d / "gpu_transfer_bundle.tar.gz").exists()),
        _cwd,
    )
    BUNDLE_TAR = WORKSPACE_ROOT / "gpu_transfer_bundle.tar.gz"
    BUNDLE_ROOT = WORKSPACE_ROOT / "offline_pipeline"
    print(f"WORKSPACE_ROOT={WORKSPACE_ROOT} | BUNDLE_TAR exists={BUNDLE_TAR.exists()}")

    # Ensure required Python packages are installed
    _required_pkgs = [
        ("huggingface_hub", "huggingface_hub>=0.25.0"),
        ("tqdm", "tqdm>=4.66.0"),
        ("rapidfuzz", "rapidfuzz>=3.9.0"),
        ("transformers", "transformers>=4.49.0"),
        ("torch", "torch"),
        ("accelerate", "accelerate"),
    ]
    _missing = [_spec for _mod, _spec in _required_pkgs if _ilu.find_spec(_mod) is None]
    if _missing:
        print(f"Installing missing Python packages: {_missing}")
        if shutil.which("uv"):
            subprocess.run(["uv", "pip", "install", "--python", sys.executable, *_missing], check=True)
        else:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_missing], check=True)

    # Download prebuilt CUDA llama.cpp release if not cached in /tmp/llama_cpp_bin
    LLAMA_DIR = Path("/tmp/llama_cpp_bin")
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    _existing_bins = list(LLAMA_DIR.rglob("llama-server"))
    if not _existing_bins:
        print("Querying ggml-org/llama.cpp releases for Ubuntu CUDA binaries...")
        _req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "molab-pipeline"},
        )
        with urllib.request.urlopen(_req, timeout=30) as _resp:
            _releases = json.loads(_resp.read().decode("utf-8"))

        _chosen_rel = None
        _chosen_bin = None
        _chosen_cuda_ver = None
        for _rel in _releases:
            _assets = _rel.get("assets") or []
            _cuda_cands = []
            for _a in _assets:
                _m = re.match(r"llama-[^-]+-bin-ubuntu-cuda-(\d+)\.(\d+)-x64\.tar\.gz$", _a["name"])
                if _m:
                    _ver = (int(_m.group(1)), int(_m.group(2)))
                    if _ver <= _driver_cuda:
                        _cuda_cands.append((_ver, _a))
            if _cuda_cands:
                _cuda_cands.sort(key=lambda _x: _x[0], reverse=True)
                _chosen_cuda_ver, _chosen_bin = _cuda_cands[0]
                _chosen_rel = _rel
                break

        if not _chosen_bin or not _chosen_rel:
            raise RuntimeError(f"No Ubuntu CUDA llama.cpp binary asset <= {_driver_cuda} found in latest releases.")

        _cudart_asset = None
        _ver_str = f"{_chosen_cuda_ver[0]}.{_chosen_cuda_ver[1]}"
        for _a in _chosen_rel.get("assets") or []:
            if re.match(rf"cudart-llama-.*cuda-{re.escape(_ver_str)}-x64\.tar\.gz$", _a["name"]):
                _cudart_asset = _a
                break

        _to_fetch = [_chosen_bin] + ([_cudart_asset] if _cudart_asset else [])
        for _a in _to_fetch:
            _dst_tgz = LLAMA_DIR / _a["name"]
            print(f"Downloading {_a['name']} ({_a['size'] / 1e6:.1f} MB)...")
            urllib.request.urlretrieve(_a["browser_download_url"], _dst_tgz)
            with tarfile.open(_dst_tgz, "r:gz") as _tf:
                try:
                    _tf.extractall(LLAMA_DIR, filter="data")
                except TypeError:
                    _tf.extractall(LLAMA_DIR)
            _dst_tgz.unlink(missing_ok=True)
        _existing_bins = list(LLAMA_DIR.rglob("llama-server"))

    if not _existing_bins:
        raise RuntimeError(f"llama-server executable not found under {LLAMA_DIR}")
    LLAMA_SERVER_BIN = _existing_bins[0]
    os.chmod(LLAMA_SERVER_BIN, 0o755)

    # Include every directory containing shared libraries inside LLAMA_DIR + standard CUDA lib dirs
    _so_dirs = sorted({str(_p.parent.resolve()) for _p in LLAMA_DIR.rglob("*.so*")})
    for _std_dir in ("/usr/local/nvidia/lib64", "/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        if os.path.isdir(_std_dir) and _std_dir not in _so_dirs:
            _so_dirs.append(_std_dir)
    _prev_ld = os.environ.get("LD_LIBRARY_PATH", "")
    LLAMA_ENV = os.environ.copy()
    LLAMA_ENV["LD_LIBRARY_PATH"] = ":".join(_so_dirs + ([_prev_ld] if _prev_ld else []))

    _dev_chk = subprocess.run(
        [str(LLAMA_SERVER_BIN), "--list-devices"],
        env=LLAMA_ENV,
        capture_output=True,
        text=True,
        check=False,
    )
    _dev_out = (_dev_chk.stdout or "") + "\n" + (_dev_chk.stderr or "")
    print(_dev_out.strip())
    if "CUDA" not in _dev_out.upper() and "RTX" not in _dev_out.upper() and "NVIDIA" not in _dev_out.upper():
        raise RuntimeError(
            "llama-server --list-devices did not report a CUDA GPU! Check LD_LIBRARY_PATH / cudart extraction."
        )

    return (
        BUNDLE_ROOT,
        BUNDLE_TAR,
        LLAMA_DIR,
        LLAMA_ENV,
        LLAMA_SERVER_BIN,
        Path,
        WORKSPACE_ROOT,
        collections,
        concurrent,
        gzip,
        http,
        json,
        os,
        re,
        shutil,
        socket,
        subprocess,
        sys,
        tarfile,
        threading,
        time,
        urllib,
    )


@app.cell
def _(BUNDLE_ROOT, BUNDLE_TAR, Path, gzip, json, os, shutil, sys, tarfile):
    """Cell 2: Unpack bundle (preserving live state), import helpers, and load pending conversations."""
    if not BUNDLE_TAR.exists():
        raise FileNotFoundError(
            f"Missing {BUNDLE_TAR}. Upload gpu_transfer_bundle.tar.gz to {BUNDLE_TAR.parent}."
        )

    ART_DIR = BUNDLE_ROOT / "artifacts"
    ENTITIES_GZ = ART_DIR / "entities.json.gz"
    TOPICS_GZ = ART_DIR / "topics.json.gz"
    LIVE_ENTITIES_PATH = ART_DIR / "_live_entities.json"
    LIVE_TOPICS_PATH = ART_DIR / "_live_topics.json"
    RESPONSES_JSONL = ART_DIR / "responses.jsonl"
    DEFERRED_JSONL = ART_DIR / "deferred.jsonl"
    FAILED_JSONL = ART_DIR / "failed.jsonl"
    RESULTS_TAR = BUNDLE_ROOT.parent / "results_for_local_db.tar.gz"

    # Extract bundle without clobbering existing live catalogs or saved responses
    _preserved_names = {
        "entities.json",
        "entities.json.gz",
        "topics.json",
        "topics.json.gz",
        "responses.jsonl",
        "responses.jsonl.gz",
        "deferred.jsonl",
        "failed.jsonl",
    }
    _extract_base = BUNDLE_ROOT.parent
    with tarfile.open(BUNDLE_TAR, "r:gz") as _tf:
        for _member in _tf.getmembers():
            _target = (_extract_base / _member.name).resolve()
            if not str(_target).startswith(str(_extract_base.resolve())):
                raise RuntimeError(f"Unsafe tar path: {_member.name}")
            if _target.name in _preserved_names and _target.exists():
                continue
            try:
                _tf.extract(_member, _extract_base, filter="data")
            except TypeError:
                _tf.extract(_member, _extract_base)

    ART_DIR.mkdir(parents=True, exist_ok=True)
    if str(BUNDLE_ROOT) not in sys.path:
        sys.path.insert(0, str(BUNDLE_ROOT))

    import prompt_spec
    import catalog_helpers
    from catalog_helpers import create_entity, create_topic, get_prompt

    def _init_live_catalog(_live_path: Path, _gz_path: Path) -> None:
        if _live_path.exists() and _live_path.stat().st_size > 0:
            _existing = prompt_spec.read_json_file(_live_path)
            if isinstance(_existing, list):
                return
        if _gz_path.exists():
            _data = prompt_spec.read_json_file(_gz_path)
        else:
            _data = []
        if not isinstance(_data, list):
            _data = []
        prompt_spec.write_json_atomic(_live_path, _data)

    _init_live_catalog(LIVE_ENTITIES_PATH, ENTITIES_GZ)
    _init_live_catalog(LIVE_TOPICS_PATH, TOPICS_GZ)

    _conv_path = ART_DIR / "conversations_min.json.gz"
    if not _conv_path.exists():
        _alt = ART_DIR / "conversations_min.json"
        if not _alt.exists():
            raise FileNotFoundError(f"Neither {_conv_path} nor {_alt} found after unpacking bundle.")
        _conv_path = _alt

    _raw_bundle = prompt_spec.read_json_file(_conv_path)
    CONVERSATIONS = (
        _raw_bundle["conversations"]
        if isinstance(_raw_bundle, dict) and "conversations" in _raw_bundle
        else list(_raw_bundle)
    )

    DONE_IDS: set[int] = set()
    if RESPONSES_JSONL.exists():
        _kept_lines = []
        with RESPONSES_JSONL.open("r", encoding="utf-8") as _rf:
            for _line in _rf:
                _s = _line.strip()
                if not _s:
                    continue
                try:
                    _rec = json.loads(_s)
                    _cid = int(_rec["conversation_id"])
                    if _cid not in DONE_IDS and isinstance(_rec.get("response"), dict):
                        DONE_IDS.add(_cid)
                        _kept_lines.append(json.dumps(_rec, ensure_ascii=False))
                except Exception:
                    continue
        # Rewrite compacted/clean responses on startup if trailing partial line existed
        _tmp_resp = RESPONSES_JSONL.with_suffix(".jsonl.tmp")
        with _tmp_resp.open("w", encoding="utf-8") as _wf:
            for _kl in _kept_lines:
                _wf.write(_kl + "\n")
        os.replace(_tmp_resp, RESPONSES_JSONL)

    # Clear stale failure artifacts when no valid responses exist yet
    if not DONE_IDS:
        for _stale in (FAILED_JSONL, DEFERRED_JSONL):
            if _stale.exists():
                _stale.unlink()

    PENDING_CONVS = [_c for _c in CONVERSATIONS if int(_c["conversation_id"]) not in DONE_IDS]
    _n_ent = len(prompt_spec.read_json_file(LIVE_ENTITIES_PATH) or [])
    _n_top = len(prompt_spec.read_json_file(LIVE_TOPICS_PATH) or [])
    print(
        f"Loaded {len(CONVERSATIONS):,} total conversations | "
        f"done={len(DONE_IDS):,} | pending={len(PENDING_CONVS):,} | "
        f"live entities={_n_ent:,}, live topics={_n_top:,}"
    )

    return (
        ART_DIR,
        CONVERSATIONS,
        DEFERRED_JSONL,
        DONE_IDS,
        ENTITIES_GZ,
        FAILED_JSONL,
        LIVE_ENTITIES_PATH,
        LIVE_TOPICS_PATH,
        PENDING_CONVS,
        RESPONSES_JSONL,
        RESULTS_TAR,
        TOPICS_GZ,
        catalog_helpers,
        create_entity,
        create_topic,
        get_prompt,
        prompt_spec,
    )


@app.cell
def _(
    ART_DIR,
    LIVE_ENTITIES_PATH,
    LIVE_TOPICS_PATH,
    LLAMA_ENV,
    LLAMA_SERVER_BIN,
    Path,
    collections,
    concurrent,
    create_entity,
    create_topic,
    get_prompt,
    http,
    json,
    os,
    prompt_spec,
    re,
    shutil,
    socket,
    subprocess,
    sys,
    threading,
    time,
):
    """Cell 3: Load Mizan-v3-3B gatekeeper, ParsBERT NER, Diba-Embed, and Gemma-4-26B-A4B-it."""
    import importlib.util as _ilu_c3
    import torch as _torch
    import torch.nn.functional as _F
    from huggingface_hub import hf_hub_download as _hf_dl
    from huggingface_hub import snapshot_download as _hf_snap
    from rapidfuzz import fuzz as _rf_fuzz
    from rapidfuzz import process as _rf_process
    from transformers import AutoModel as _AutoModel
    from transformers import AutoTokenizer as _AutoTokenizer
    from transformers import pipeline as _hf_pipeline

    # ── Pipeline Tunables ────────────────────────────────────────────────────────
    MIZAN_THRESHOLD = 0.35          # Conservative gate: keep all informative/borderline threads
    MIZAN_MAX_CHARS = 6000          # Head+tail limit for Mizan check
    TOP_N_ENTITIES = 60             # Max entities injected into Stage 3 Gemma 4 prompt
    CONCURRENCY = 24                # Bounded parallel pipeline workers across 96 GB / 4 vCPU
    PER_SLOT_CTX = 16384            # Context budget per concurrent Gemma 4 slot
    MAX_OUTPUT_TOKENS = 3072
    GEMMA_MODEL_NAME = "gemma-4-26b-a4b"
    _GEMMA_REPO = "unsloth/gemma-4-26B-A4B-it-GGUF"
    _GEMMA_FILE = "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"  # Or "gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf"
    _MIZAN_GGUF_REPO = "Nimruz/Mizan-v3-3B-GGUF"
    _MIZAN_GGUF_FILE = "mizan-v3-3b-Q4_K_M.gguf"
    _MIZAN_PT_REPO = "Nimruz/Mizan-v3-3B"
    _NER_REPO = "HooshvareLab/bert-fa-zwnj-base-ner"
    _DIBA_REPO = "Dibachain/Diba-Embed"
    _DIBA_QUERY_PREFIX = "Instruct: Given a query, retrieve passages that answer it\nQuery: "

    # Clean up any leftover llama-server processes from interrupted runs
    subprocess.run(["pkill", "-9", "-f", "llama-server"], check=False, capture_output=True)
    time.sleep(0.5)

    _server_procs: list[subprocess.Popen] = []
    _log_handles: list = []

    def cleanup_llama_servers() -> None:
        for _p in list(_server_procs):
            if _p.poll() is None:
                _p.terminate()
        _deadline = time.time() + 5.0
        for _p in list(_server_procs):
            _rem = max(0.1, _deadline - time.time())
            try:
                _p.wait(timeout=_rem)
            except subprocess.TimeoutExpired:
                _p.kill()
        _server_procs.clear()
        for _fh in list(_log_handles):
            try:
                _fh.close()
            except Exception:
                pass
        _log_handles.clear()

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
            _s.bind(("127.0.0.1", 0))
            return int(_s.getsockname()[1])

    def _wait_llama_health(_port: int, _proc: subprocess.Popen, _log_path: Path, _timeout_s: int = 300) -> None:
        _t0 = time.time()
        while time.time() - _t0 < _timeout_s:
            if _proc.poll() is not None:
                _tail = _log_path.read_text(encoding="utf-8", errors="ignore")[-4000:] if _log_path.exists() else ""
                raise RuntimeError(f"llama-server exited early ({_proc.returncode}). Log tail:\n{_tail}")
            try:
                _conn = http.client.HTTPConnection("127.0.0.1", _port, timeout=3)
                _conn.request("GET", "/health")
                _resp = _conn.getresponse()
                _body = _resp.read().decode("utf-8", errors="ignore")
                _conn.close()
                if _resp.status == 200 and '"ok"' in _body:
                    return
            except Exception:
                pass
            time.sleep(1.0)
        raise TimeoutError(f"llama-server on port {_port} did not become healthy within {_timeout_s}s.")

    # Thread-local keep-alive HTTP client helper
    _tls = threading.local()

    def _http_post_json(_port: int, _path: str, _payload: dict, _timeout: int = 300) -> tuple[int, str]:
        _conns = getattr(_tls, "conns", None)
        if _conns is None:
            _conns = {}
            _tls.conns = _conns
        _body_bytes = json.dumps(_payload, ensure_ascii=False).encode("utf-8")
        _headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        for _attempt in range(2):
            _conn = _conns.get(_port)
            if _conn is None:
                _conn = http.client.HTTPConnection("127.0.0.1", _port, timeout=_timeout)
                _conns[_port] = _conn
            try:
                _conn.request("POST", _path, body=_body_bytes, headers=_headers)
                _resp = _conn.getresponse()
                _txt = _resp.read().decode("utf-8", errors="replace")
                return int(_resp.status), _txt
            except (http.client.HTTPException, BrokenPipeError, ConnectionResetError, OSError):
                try:
                    _conn.close()
                except Exception:
                    pass
                _conns.pop(_port, None)
                if _attempt == 1:
                    raise
        raise RuntimeError("Unreachable HTTP retry state")

    def _head_tail(_txt: str, _max_chars: int) -> str:
        if len(_txt) <= _max_chars:
            return _txt
        _half = (_max_chars - 24) // 2
        return _txt[:_half] + "\n...[truncated]...\n" + _txt[-_half:]

    # ── 1. Stage 1: Nimruz/Mizan-v3-3B Gatekeeper ───────────────────────────────
    _MIZAN_QUESTIONS = {
        "has_useful_claims": {
            "type": "choice",
            "instructions": (
                "این گفت‌وگو از گروه دانشجویی دانشگاه صنعتی قم (QUT) است. "
                "آیا این گفت‌وگو حداقل یک ادعا، نظر، تجربه، راهنمایی، اطلاعات واقعی یا نکته مفید "
                "درباره دانشگاه، اساتید، دروس، امتحانات، سامانه‌ها، خوابگاه، امور اداری، رشته‌ها، "
                "رویدادها یا موضوعات علمی/فنی دارد؟ "
                "فقط اگر صرفاً احوالپرسی، تشکر ساده، شوخی کوتاه، استیکر، لینک بدون توضیح "
                "یا پرسش بی‌پاسخ بدون هیچ اطلاعاتی است گزینه no را بزنید."
            ),
            "criteria": {
                "yes": "دارای حداقل یک نکته، نظر، تجربه، اطلاعات، توصیه یا موضوع قابل استخراج درباره افراد، دروس، سازمان‌ها، مکان‌ها، سامانه‌ها یا مفاهیم است",
                "no": "فقط احوالپرسی، تعارف، ایموجی، لینک خام، پاسخ بسیار کوتاه یا گفت‌وگوی بی‌محتوا بدون هیچ ادعا یا اطلاعات مفیدی است",
            },
        }
    }

    def _extract_mizan_yes(_res: dict) -> tuple[float, str]:
        _ans = (_res.get("answers") or {}).get("has_useful_claims") or {}
        _probs = _ans.get("probabilities") or _ans.get("probs") or {}
        _choice = str(_ans.get("choice") or "").strip().lower()
        if isinstance(_probs, dict) and "yes" in _probs:
            _p = float(_probs["yes"])
            return _p, (_choice or ("yes" if _p >= 0.5 else "no"))
        if isinstance(_ans.get("score"), (int, float)):
            _s = float(_ans["score"])
            return _s, (_choice or ("yes" if _s >= 0.5 else "no"))
        return (1.0 if _choice == "yes" else 0.0), (_choice or "unknown")

    print(f"[1/4] Downloading & starting Mizan ({_MIZAN_GGUF_REPO})...")
    _mizan_gguf = _hf_dl(repo_id=_MIZAN_GGUF_REPO, filename=_MIZAN_GGUF_FILE)
    _mizan_port = _free_port()
    _mizan_log = ART_DIR / "mizan_server.log"
    _mizan_log_f = open(_mizan_log, "w", encoding="utf-8")
    _log_handles.append(_mizan_log_f)
    _mizan_proc = subprocess.Popen(
        [
            str(LLAMA_SERVER_BIN),
            "-m",
            str(_mizan_gguf),
            "--alias",
            "mizan-v3-3b",
            "--host",
            "127.0.0.1",
            "--port",
            str(_mizan_port),
            "-ngl",
            "99",
            "-c",
            "32768",
            "-np",
            "16",
            "-b",
            "8192",
            "-ub",
            "8192",
            "--kv-unified",
            "--cont-batching",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--threads-http",
            "8",
        ],
        env=LLAMA_ENV,
        stdout=_mizan_log_f,
        stderr=subprocess.STDOUT,
    )
    _server_procs.append(_mizan_proc)
    _wait_llama_health(_mizan_port, _mizan_proc, _mizan_log, _timeout_s=180)

    _probe_payload = {
        "model": "mizan-v3-3b",
        "state": {"conversation": "[1 | 2024 | ali]: سلام صبح بخیر دوستان"},
        "questions": _MIZAN_QUESTIONS,
    }
    _st_m, _txt_m = _http_post_json(_mizan_port, "/v1/systemone", _probe_payload, _timeout=60)
    _use_mizan_http = False
    _mizan_pt_model = None
    _mizan_pt_proc = None
    _mizan_jsm = None
    _mizan_pt_lock = threading.Lock()

    if _st_m == 200:
        try:
            _probe_json = json.loads(_txt_m)
            if isinstance(_probe_json.get("answers"), dict):
                _use_mizan_http = True
                _py, _ch = _extract_mizan_yes(_probe_json)
                MIZAN_MODE = f"llamacpp_systemone (port={_mizan_port}, probe yes={_py:.3f} [{_ch}])"
                print(f"Mizan ready via {MIZAN_MODE}")
        except Exception:
            pass

    if not _use_mizan_http:
        print(f"llama-server /v1/systemone probe returned HTTP {_st_m}; falling back to PyTorch Nimruz/Mizan-v3-3B...")
        _mizan_proc.terminate()
        try:
            _mizan_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _mizan_proc.kill()
        _server_procs.remove(_mizan_proc)
        try:
            _mizan_log_f.close()
        except Exception:
            pass
        if _mizan_log_f in _log_handles:
            _log_handles.remove(_mizan_log_f)

        _mizan_dir = Path(_hf_snap(repo_id=_MIZAN_PT_REPO))
        if str(_mizan_dir) not in sys.path:
            sys.path.insert(0, str(_mizan_dir))
        _spec_m = _ilu_c3.spec_from_file_location("mizan_joint_schema_model", str(_mizan_dir / "joint_schema_model.py"))
        _mizan_jsm = _ilu_c3.module_from_spec(_spec_m)
        _spec_m.loader.exec_module(_mizan_jsm)
        _mizan_pt_model, _mizan_pt_proc = _mizan_jsm.load_release_model(str(_mizan_dir), device="cuda")
        MIZAN_MODE = "pytorch_joint_schema_model (cuda)"
        print(f"Mizan ready via {MIZAN_MODE}")

    def mizan_check(_conv_text: str) -> tuple[float, str]:
        _clipped = _head_tail(_conv_text, MIZAN_MAX_CHARS)
        _payload = {
            "model": "mizan-v3-3b",
            "state": {"conversation": _clipped},
            "questions": _MIZAN_QUESTIONS,
        }
        if _use_mizan_http:
            _st, _body = _http_post_json(_mizan_port, "/v1/systemone", _payload, _timeout=90)
            if _st != 200:
                raise RuntimeError(f"Mizan HTTP {_st}: {_body[:300]}")
            return _extract_mizan_yes(json.loads(_body))
        with _mizan_pt_lock:
            _out = _mizan_jsm.systemone(_mizan_pt_model, _mizan_pt_proc, _payload)
        return _extract_mizan_yes(_out)

    # ── 2. Stage 2A: ParsBERT NER (HooshvareLab/bert-fa-zwnj-base-ner) ──────────
    print(f"[2/4] Loading ParsBERT NER ({_NER_REPO}) on CUDA...")
    _ner_tok = _AutoTokenizer.from_pretrained(_NER_REPO, model_max_length=512)
    _ner_tok.model_max_length = 512
    _ner_pipe = _hf_pipeline(
        "token-classification",
        model=_NER_REPO,
        tokenizer=_ner_tok,
        aggregation_strategy="simple",
        device=0 if _torch.cuda.is_available() else -1,
    )
    _ner_lock = threading.Lock()
    _KEEP_NER_TAGS = {"PER", "ORG", "LOC", "FAC", "PRO", "EVE"}
    _TURN_HEADER_RE = re.compile(r"^\[[^\]]+\]:\s*", flags=re.MULTILINE)
    _HASHTAG_RE = re.compile(r"#([\w\u200c]+)")

    def _clean_for_ner(_text: str) -> str:
        return _TURN_HEADER_RE.sub("", _text).strip()

    def _extract_ner_spans(_cleaned: str) -> list[str]:
        if not _cleaned:
            return []
        _windows: list[str] = []
        _buf: list[str] = []
        _buf_len = 0
        for _ln in _cleaned.splitlines():
            _ln = _ln.strip()
            if not _ln:
                continue
            if _buf_len + len(_ln) + 1 > 850 and _buf:
                _windows.append("\n".join(_buf))
                if len(_windows) >= 4:
                    break
                _buf = [_ln[:850]]
                _buf_len = len(_buf[0])
            else:
                _buf.append(_ln[:850])
                _buf_len += len(_ln) + 1
        if _buf and len(_windows) < 4:
            _windows.append("\n".join(_buf))
        if not _windows:
            return []

        with _ner_lock, _torch.inference_mode():
            _results = _ner_pipe(_windows, batch_size=len(_windows))
        if _results and isinstance(_results[0], dict):
            _results = [_results]

        _seen: set[str] = set()
        _spans: list[str] = []
        for _win_ents in _results:
            for _ent in _win_ents:
                if _ent.get("entity_group") not in _KEEP_NER_TAGS or float(_ent.get("score", 0.0)) < 0.45:
                    continue
                _w = str(_ent.get("word") or "").replace("##", "").strip(" \t\r\n،,.!؟?;:\"'()[]")
                if len(_w) >= 2:
                    _nk = prompt_spec.normalize_lookup_key(_w)
                    if _nk and _nk not in _seen:
                        _seen.add(_nk)
                        _spans.append(_w)

        for _ht in _HASHTAG_RE.findall(_cleaned):
            _ht_clean = _ht.replace("_", " ").replace("\u200c", " ").strip()
            _nk = prompt_spec.normalize_lookup_key(_ht_clean)
            if len(_nk) >= 2 and _nk not in _seen:
                _seen.add(_nk)
                _spans.append(_ht_clean)
        return _spans

    # Startup probe ensures TokenClassificationPipeline works immediately before Cell 4 starts
    _ner_probe_spans = _extract_ner_spans("دکتر احمدی در دانشگاه صنعتی قم تدریس می‌کند.")
    print(f"ParsBERT NER ready (probe spans={len(_ner_probe_spans)})")

    # ── 3. Stage 2B: Diba-Embed (Dibachain/Diba-Embed) Local GPU ────────────────
    print(f"[3/4] Loading Diba-Embed ({_DIBA_REPO}) on CUDA...")
    _diba_tok = _AutoTokenizer.from_pretrained(_DIBA_REPO, padding_side="left")
    _diba_model = _AutoModel.from_pretrained(
        _DIBA_REPO,
        trust_remote_code=True,
        torch_dtype=_torch.bfloat16 if _torch.cuda.is_available() else _torch.float32,
    )
    if _torch.cuda.is_available():
        _diba_model = _diba_model.to("cuda")
    _diba_model.eval()
    _diba_lock = threading.Lock()

    def _embed_texts(_texts: list[str], _is_query: bool) -> _torch.Tensor:
        if not _texts:
            return _torch.empty((0, 1024), dtype=_torch.float32, device=_diba_model.device)
        _inputs = [(_DIBA_QUERY_PREFIX + _t if _is_query else _t) for _t in _texts]
        _chunks: list[_torch.Tensor] = []
        _bs = 32
        for _i in range(0, len(_inputs), _bs):
            _batch = _inputs[_i : _i + _bs]
            _enc = _diba_tok(_batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            _enc = {_k: _v.to(_diba_model.device) for _k, _v in _enc.items()}
            with _diba_lock, _torch.inference_mode():
                _h = _diba_model(**_enc).last_hidden_state
                _lengths = _enc["attention_mask"].sum(dim=1) - 1
                _vecs = _h[_torch.arange(_h.size(0), device=_h.device), _lengths]
                _chunks.append(_F.normalize(_vecs.float(), dim=1))
        return _torch.cat(_chunks, dim=0)

    def embed_docs(_texts: list[str]) -> _torch.Tensor:
        return _embed_texts(_texts, _is_query=False)

    def _format_entity_doc(_e: dict) -> str:
        _name = str(_e.get("canonical_name") or "").strip()
        _etype = str(_e.get("entity_type") or "").strip()
        _desc = str(_e.get("description") or "").strip()
        _head = f"{_name} ({_etype})" if _etype else _name
        return f"{_head}: {_desc}" if _desc else _head

    # ── Shared Live Catalog Cache & Thread-Safe Vector Matrix ───────────────────
    CATALOG_LOCK = threading.Lock()
    _LIVE_ENTITIES_CACHE: list[dict] = list(prompt_spec.read_json_file(LIVE_ENTITIES_PATH) or [])
    _LIVE_ENTITY_IDS: set[int] = {int(_e["id"]) for _e in _LIVE_ENTITIES_CACHE}
    _LIVE_ENTITY_NORM_NAMES: list[str] = [
        prompt_spec.normalize_lookup_key(str(_e.get("canonical_name") or "")) for _e in _LIVE_ENTITIES_CACHE
    ]
    _LIVE_TOPICS_CACHE: list[dict] = list(prompt_spec.read_json_file(LIVE_TOPICS_PATH) or [])
    _LIVE_TOPIC_IDS: set[int] = {int(_t["id"]) for _t in _LIVE_TOPICS_CACHE}

    _ENTITY_EMB_MATRIX = embed_docs([_format_entity_doc(_e) for _e in _LIVE_ENTITIES_CACHE])
    print(f"Pre-embedded {len(_LIVE_ENTITIES_CACHE):,} initial entities -> tensor shape {tuple(_ENTITY_EMB_MATRIX.shape)}")

    # Per-thread small scratch directory so catalog_helpers.get_prompt is ALWAYS used even with Top-N slicing
    _TOPN_SCRATCH_DIR = Path("/tmp/qut_topn_slots")
    _TOPN_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    _LIVE_ENT_KEY_TO_ID: dict[str, int] = {
        prompt_spec.normalize_lookup_key(str(_e.get("canonical_name") or "")): int(_e["id"])
        for _e in _LIVE_ENTITIES_CACHE
        if prompt_spec.normalize_lookup_key(str(_e.get("canonical_name") or ""))
    }
    _LIVE_TOP_KEY_TO_ID: dict[str, int] = {}
    for _t in _LIVE_TOPICS_CACHE:
        _t_name = str(_t.get("name") or "")
        for _tk in (prompt_spec.normalize_topic_slug(_t_name), prompt_spec.normalize_lookup_key(_t_name)):
            if _tk:
                _LIVE_TOP_KEY_TO_ID[_tk] = int(_t["id"])

    def _rank_candidates_once(_conv_text: str) -> tuple[list[dict], bool, list[str]]:
        """Run Stage 2A (ParsBERT NER + RapidFuzz) + Stage 2B (Diba-Embed) once and return ranked entities."""
        with CATALOG_LOCK:
            _ents_snap = list(_LIVE_ENTITIES_CACHE)
            _norms_snap = list(_LIVE_ENTITY_NORM_NAMES)
            _emb_snap = _ENTITY_EMB_MATRIX

        if len(_ents_snap) <= TOP_N_ENTITIES:
            return _ents_snap, True, []

        _cleaned = _clean_for_ner(_conv_text)
        _ner_spans = _extract_ner_spans(_cleaned)
        _n = len(_ents_snap)

        # 2A: Normalized exact substring + RapidFuzz WRatio
        _lex = [0.0] * _n
        _norm_conv = prompt_spec.normalize_lookup_key(_cleaned)
        for _idx, _nk in enumerate(_norms_snap):
            if len(_nk) >= 3 and _nk in _norm_conv:
                _lex[_idx] = 1.0

        for _sp in _ner_spans[:20]:
            _nsp = prompt_spec.normalize_lookup_key(_sp)
            if len(_nsp) < 2:
                continue
            for _match_str, _score, _idx in _rf_process.extract(
                _nsp,
                _norms_snap,
                scorer=_rf_fuzz.WRatio,
                score_cutoff=72.0,
                limit=10,
            ):
                _s01 = float(_score) / 100.0
                if _s01 > _lex[_idx]:
                    _lex[_idx] = _s01

        # 2B: Diba-Embed semantic retrieval (whole text + extracted NER spans)
        _queries = [_head_tail(_cleaned or _conv_text, 1200)]
        if _ner_spans:
            _queries.append(" ، ".join(_ner_spans[:25]))
        _q_vecs = _embed_texts(_queries, _is_query=True)
        _sims = (_q_vecs @ _emb_snap.T).max(dim=0).values.clamp(0.0, 1.0).cpu().tolist()

        # Fusion ranking -> keep sorted by score descending so O(1) prefix slices preserve Top-K
        _ranked_indices = sorted(
            range(_n),
            key=lambda _i: (0.55 * _sims[_i] + 0.45 * _lex[_i] + (0.25 if _lex[_i] >= 0.99 else 0.0)),
            reverse=True,
        )[:TOP_N_ENTITIES]
        return [_ents_snap[_i] for _i in _ranked_indices], False, _ner_spans

    def _render_reordered_prompt(
        _conv_id: int,
        _conv_text: str,
        _ranked_ents: list[dict],
        _use_full_catalog: bool,
        _limit_n: int,
    ) -> str:
        _template_str = json.dumps(
            {
                "existing_topics": prompt_spec.TOPICS_PLACEHOLDER,
                "existing_entities": prompt_spec.ENTITIES_PLACEHOLDER,
                "conversation_id": int(_conv_id),
                "conversation_text": str(_conv_text),
            },
            ensure_ascii=False,
            indent=2,
        )
        if _use_full_catalog and len(_ranked_ents) <= _limit_n:
            return str(get_prompt(_template_str, LIVE_ENTITIES_PATH, LIVE_TOPICS_PATH))
        # Sort selected slice ascending by ID for prompt KV prefix stability
        _selected = sorted(_ranked_ents[:_limit_n], key=lambda _e: int(_e["id"]))
        _slot_path = _TOPN_SCRATCH_DIR / f"entities_{threading.get_ident()}.json"
        _slot_path.write_text(json.dumps(_selected, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(get_prompt(_template_str, _slot_path, LIVE_TOPICS_PATH))

    def select_top_n_entities(_conv_id: int, _conv_text: str, _top_n: int = TOP_N_ENTITIES) -> tuple[str, list[str]]:
        """Run Stage 2A (ParsBERT NER + RapidFuzz) + Stage 2B (Diba-Embed) and build reordered prompt via get_prompt."""
        _ranked_ents, _use_full, _ner_spans = _rank_candidates_once(_conv_text)
        return _render_reordered_prompt(_conv_id, _conv_text, _ranked_ents, _use_full, _top_n), _ner_spans

    def sync_catalog_and_remap(_parsed: dict) -> tuple[dict, int, int]:
        """Persist new_entities / new_topics via catalog_helpers, update Diba matrix, and link IDs."""
        nonlocal _ENTITY_EMB_MATRIX
        _new_ents_in = list(_parsed.get("new_entities") or [])
        _new_tops_in = list(_parsed.get("new_topics") or [])
        _claims = list(_parsed.get("claims") or [])

        _added_ent_count = 0
        _added_top_count = 0

        with CATALOG_LOCK:
            _created_rows: list[dict] = []
            _out_ents: list[dict] = []
            _seen_ent_ids: set[int] = set()
            for _ent in _new_ents_in:
                if not isinstance(_ent, dict):
                    continue
                _cname = str(_ent.get("canonical_name") or "").strip()
                if not _cname:
                    continue
                _res = create_entity(
                    LIVE_ENTITIES_PATH,
                    canonical_name=_cname,
                    entity_type=_ent.get("entity_type"),
                    description=_ent.get("description"),
                )
                _real_id = int(_res["id"])
                _ekey = prompt_spec.normalize_lookup_key(_res["canonical_name"])
                if _ekey:
                    _LIVE_ENT_KEY_TO_ID[_ekey] = _real_id
                _orig_ekey = prompt_spec.normalize_lookup_key(_cname)
                if _orig_ekey:
                    _LIVE_ENT_KEY_TO_ID.setdefault(_orig_ekey, _real_id)
                if _real_id not in _LIVE_ENTITY_IDS:
                    _LIVE_ENTITY_IDS.add(_real_id)
                    _LIVE_ENTITIES_CACHE.append(_res)
                    _LIVE_ENTITY_NORM_NAMES.append(_ekey)
                    _created_rows.append(_res)
                    _added_ent_count += 1
                if _real_id not in _seen_ent_ids:
                    _seen_ent_ids.add(_real_id)
                    _out_ents.append(
                        {
                            "canonical_name": _res["canonical_name"],
                            "entity_type": _res.get("entity_type"),
                            "description": _res.get("description"),
                        }
                    )

            if _created_rows:
                _new_vecs = embed_docs([_format_entity_doc(_r) for _r in _created_rows])
                _ENTITY_EMB_MATRIX = (
                    _new_vecs
                    if _ENTITY_EMB_MATRIX.numel() == 0
                    else _torch.cat([_ENTITY_EMB_MATRIX, _new_vecs], dim=0)
                )

            # Two-pass topic creation so parent_topic_name links within the same response resolve
            _proposed_topic_slugs = {
                prompt_spec.normalize_topic_slug(str(_t.get("name") or ""))
                for _t in _new_tops_in
                if isinstance(_t, dict) and str(_t.get("name") or "").strip()
            }
            _remaining: list[dict] = []
            _out_tops: list[dict] = []
            _seen_top_ids: set[int] = set()

            def _record_created_topic(_res_t: dict, _raw_t: dict) -> None:
                nonlocal _added_top_count
                _tid = int(_res_t["id"])
                _rname = str(_res_t.get("name") or "")
                for _tk in (
                    prompt_spec.normalize_topic_slug(_rname),
                    prompt_spec.normalize_lookup_key(_rname),
                    prompt_spec.normalize_topic_slug(str(_raw_t.get("name") or "")),
                ):
                    if _tk:
                        _LIVE_TOP_KEY_TO_ID[_tk] = _tid
                if _tid not in _LIVE_TOPIC_IDS:
                    _LIVE_TOPIC_IDS.add(_tid)
                    _LIVE_TOPICS_CACHE.append(_res_t)
                    _added_top_count += 1
                if _tid not in _seen_top_ids:
                    _seen_top_ids.add(_tid)
                    _out_tops.append(
                        {
                            "name": _res_t["name"],
                            "description": _res_t.get("description"),
                            "parent_topic_id": _res_t.get("parent_id"),
                            "parent_topic_name": _raw_t.get("parent_topic_name"),
                        }
                    )

            for _t in _new_tops_in:
                if not isinstance(_t, dict) or not str(_t.get("name") or "").strip():
                    continue
                _pname = str(_t.get("parent_topic_name") or "").strip() or None
                _pslug = prompt_spec.normalize_topic_slug(_pname) if _pname else ""
                _pid_val = _t.get("parent_topic_id")
                if _pid_val is None and _pslug and _pslug in _proposed_topic_slugs and _pslug not in _LIVE_TOP_KEY_TO_ID:
                    _remaining.append(_t)
                    continue
                _res_t = create_topic(
                    LIVE_TOPICS_PATH,
                    name=str(_t["name"]).strip(),
                    description=_t.get("description"),
                    parent_topic_id=int(_pid_val) if _pid_val is not None else None,
                    parent_topic_name=_pname,
                )
                _record_created_topic(_res_t, _t)

            for _t in _remaining:
                _pname = str(_t.get("parent_topic_name") or "").strip() or None
                _pslug = prompt_spec.normalize_topic_slug(_pname) if _pname else ""
                _mapped_pid = _LIVE_TOP_KEY_TO_ID.get(_pslug) if _pslug else None
                _res_t = create_topic(
                    LIVE_TOPICS_PATH,
                    name=str(_t["name"]).strip(),
                    description=_t.get("description"),
                    parent_topic_id=_mapped_pid,
                    parent_topic_name=_pname,
                )
                _record_created_topic(_res_t, _t)

            # Snapshot key->ID maps while holding CATALOG_LOCK so claim resolution is lock-free
            _ent_map_snap = dict(_LIVE_ENT_KEY_TO_ID)
            _top_map_snap = dict(_LIVE_TOP_KEY_TO_ID)

        # Backfill existing_entity_id / existing_topic_id on claim links using canonical catalog IDs
        for _c in _claims:
            if not isinstance(_c, dict):
                continue
            for _ce in _c.get("entities") or []:
                if not isinstance(_ce, dict):
                    continue
                _ek = prompt_spec.normalize_lookup_key(str(_ce.get("canonical_name") or ""))
                if _ek and _ek in _ent_map_snap:
                    _ce["existing_entity_id"] = _ent_map_snap[_ek]
            for _ct in _c.get("topics") or []:
                if not isinstance(_ct, dict):
                    continue
                _tname = str(_ct.get("topic_name") or "")
                _tk = prompt_spec.normalize_topic_slug(_tname) or prompt_spec.normalize_lookup_key(_tname)
                if _tk and _tk in _top_map_snap:
                    _ct["existing_topic_id"] = _top_map_snap[_tk]

        _normalized = {
            "new_entities": _out_ents,
            "new_topics": _out_tops,
            "claims": _claims,
        }
        return _normalized, _added_ent_count, _added_top_count

    # ── 4. Stage 3: Main Gemma 4 LLM via CUDA llama-server ──────────────────────
    print(f"[4/4] Downloading & starting Gemma 4 ({_GEMMA_REPO} / {_GEMMA_FILE})...")
    _gemma_gguf = _hf_dl(repo_id=_GEMMA_REPO, filename=_GEMMA_FILE)
    _gemma_port = _free_port()
    _gemma_log = ART_DIR / "gemma_server.log"
    _gemma_log_f = open(_gemma_log, "w", encoding="utf-8")
    _log_handles.append(_gemma_log_f)
    _gemma_proc = subprocess.Popen(
        [
            str(LLAMA_SERVER_BIN),
            "-m",
            str(_gemma_gguf),
            "--alias",
            GEMMA_MODEL_NAME,
            "--host",
            "127.0.0.1",
            "--port",
            str(_gemma_port),
            "-ngl",
            "999",
            "-c",
            str(PER_SLOT_CTX * CONCURRENCY),
            "-np",
            str(CONCURRENCY),
            "--kv-unified",
            "--cont-batching",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-b",
            "4096",
            "-ub",
            "2048",
            "--threads-http",
            "16",
            "--chat-template-kwargs",
            '{"enable_thinking": false}',
        ],
        env=LLAMA_ENV,
        stdout=_gemma_log_f,
        stderr=subprocess.STDOUT,
    )
    _server_procs.append(_gemma_proc)
    _wait_llama_health(_gemma_port, _gemma_proc, _gemma_log, _timeout_s=360)

    _STRICT_RESPONSE_FORMAT = prompt_spec.build_response_format_dict()

    # Probe Gemma 4 once at startup to fail fast on flag/template incompatibility
    _gemma_probe = {
        "model": GEMMA_MODEL_NAME,
        "messages": [
            {"role": "system", "content": "Reply strictly with a JSON object."},
            {"role": "user", "content": '{"ping": true}'},
        ],
        "temperature": 0.0,
        "max_tokens": 32,
        "response_format": {"type": "json_object"},
    }
    _gst, _gbody = _http_post_json(_gemma_port, "/v1/chat/completions", _gemma_probe, _timeout=60)
    if _gst != 200:
        raise RuntimeError(f"Gemma 4 startup probe failed HTTP {_gst}: {_gbody[:400]}")
    print(f"Gemma 4 ready on port {_gemma_port} (concurrency={CONCURRENCY}, ctx/slot={PER_SLOT_CTX})")

    def _compute_prompt_limit() -> int:
        try:
            _limit = prompt_spec.compute_effective_prompt_limit(
                PER_SLOT_CTX, MAX_OUTPUT_TOKENS, None, 0.10
            )
            return int(_limit) if _limit is not None else int((PER_SLOT_CTX - MAX_OUTPUT_TOKENS) * 0.90)
        except Exception:
            return int((PER_SLOT_CTX - MAX_OUTPUT_TOKENS) * 0.90)

    _PROMPT_LIMIT = _compute_prompt_limit()

    def _validate_stage3_text(_raw_text: str) -> dict:
        _s = (_raw_text or "").strip()
        if _s.startswith("```"):
            _s = re.sub(r"^```(?:json)?\s*|\s*```$", "", _s, flags=re.IGNORECASE | re.DOTALL).strip()
        if not _s.startswith("{") and "{" in _s and "}" in _s:
            _s = _s[_s.find("{") : _s.rfind("}") + 1]
        _obj = json.loads(_s)
        if not isinstance(_obj, dict) or not {"new_entities", "new_topics", "claims"}.issubset(_obj.keys()):
            raise ValueError("Missing required keys (new_entities/new_topics/claims)")
        if not all(isinstance(_obj[_k], list) for _k in ("new_entities", "new_topics", "claims")):
            raise ValueError("Top-level fields must be JSON lists")
        return prompt_spec.parse_model_response_payload(_s)

    def gemma_complete(_conv_id: int, _conv_text: str) -> tuple[dict, bool, bool]:
        """Run Stage 2 retrieval + Stage 3 Gemma 4 extraction (json_object -> json_schema retry).

        Returns (parsed_dict, used_schema_fallback, is_deferred).
        """
        _ranked_ents, _use_full, _ = _rank_candidates_once(_conv_text)
        _user_prompt = ""
        for _n_cand in (TOP_N_ENTITIES, 25, 10, 0):
            _candidate_prompt = _render_reordered_prompt(
                _conv_id, _conv_text, _ranked_ents, _use_full, _n_cand
            )
            _messages = [
                {"role": "system", "content": prompt_spec.SYSTEM_PROMPT},
                {"role": "user", "content": _candidate_prompt},
            ]
            if prompt_spec.estimate_payload_tokens({"messages": _messages}) <= _PROMPT_LIMIT or _n_cand == 0:
                _user_prompt = _candidate_prompt
                break

        _messages = [
            {"role": "system", "content": prompt_spec.SYSTEM_PROMPT},
            {"role": "user", "content": _user_prompt},
        ]
        if prompt_spec.estimate_payload_tokens({"messages": _messages}) > _PROMPT_LIMIT:
            return {"reason": "estimated_prompt_exceeds_context_limit"}, False, True

        # Attempt 1: lightweight {"type": "json_object"} avoids 4-vCPU GBNF bitmask stall
        _req1 = {
            "model": GEMMA_MODEL_NAME,
            "messages": _messages,
            "temperature": 0.0,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "response_format": {"type": "json_object"},
        }
        _st1, _body1 = _http_post_json(_gemma_port, "/v1/chat/completions", _req1, _timeout=300)
        if prompt_spec.is_context_length_error(_st1, _body1):
            return {"reason": f"context_overflow_http_{_st1}", "detail": _body1[:300]}, False, True
        if _st1 != 200:
            raise RuntimeError(f"Gemma HTTP {_st1}: {_body1[:400]}")

        _j1 = json.loads(_body1)
        _ch1 = (_j1.get("choices") or [{}])[0]
        _raw1 = ((_ch1.get("message") or {}).get("content")) or ""
        try:
            return _validate_stage3_text(_raw1), False, False
        except Exception:
            pass

        # Attempt 2: strict GBNF json_schema fallback (~1-3% edge cases)
        _req2 = {
            "model": GEMMA_MODEL_NAME,
            "messages": _messages,
            "temperature": 0.0,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "response_format": _STRICT_RESPONSE_FORMAT,
        }
        _st2, _body2 = _http_post_json(_gemma_port, "/v1/chat/completions", _req2, _timeout=300)
        if prompt_spec.is_context_length_error(_st2, _body2):
            return {"reason": f"context_overflow_http_{_st2}", "detail": _body2[:300]}, True, True
        if _st2 != 200:
            raise RuntimeError(f"Gemma schema-retry HTTP {_st2}: {_body2[:400]}")

        _j2 = json.loads(_body2)
        _raw2 = (((_j2.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        return _validate_stage3_text(_raw2), True, False

    PipelineStats = collections.Counter

    return (
        CATALOG_LOCK,
        CONCURRENCY,
        GEMMA_MODEL_NAME,
        MAX_OUTPUT_TOKENS,
        MIZAN_MAX_CHARS,
        MIZAN_MODE,
        MIZAN_THRESHOLD,
        PER_SLOT_CTX,
        PipelineStats,
        TOP_N_ENTITIES,
        cleanup_llama_servers,
        embed_docs,
        gemma_complete,
        mizan_check,
        select_top_n_entities,
        sync_catalog_and_remap,
    )


@app.cell
def _(
    CATALOG_LOCK,
    CONCURRENCY,
    DEFERRED_JSONL,
    ENTITIES_GZ,
    FAILED_JSONL,
    LIVE_ENTITIES_PATH,
    LIVE_TOPICS_PATH,
    MIZAN_THRESHOLD,
    PENDING_CONVS,
    RESPONSES_JSONL,
    TOPICS_GZ,
    cleanup_llama_servers,
    concurrent,
    gemma_complete,
    json,
    mizan_check,
    os,
    prompt_spec,
    subprocess,
    sync_catalog_and_remap,
    threading,
    time,
):
    """Cell 4: Execute per-conversation 3-stage streaming pipeline with stacked tqdm + GPU/VRAM monitor."""
    from tqdm.auto import tqdm as _tqdm

    RUN_SUMMARY = {
        "ok": 0,
        "pruned": 0,
        "deferred": 0,
        "failed": 0,
        "schema_fallbacks": 0,
        "new_entities": 0,
        "new_topics": 0,
    }

    if not PENDING_CONVS:
        print("All conversations are already completed in responses.jsonl; nothing to run.")
    else:
        _write_lock = threading.Lock()
        _abort_event = threading.Event()
        _stop_gpu_mon = threading.Event()
        _fsync_counter = [0]

        def _query_gpu_stats() -> str:
            try:
                _res = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=3,
                )
                if _res.returncode == 0 and _res.stdout.strip():
                    _parts = [_p.strip() for _p in _res.stdout.strip().splitlines()[0].split(",")]
                    _util, _used_mib, _tot_mib, _temp = (
                        float(_parts[0]),
                        float(_parts[1]),
                        float(_parts[2]),
                        _parts[3],
                    )
                    _used_gb = _used_mib / 1024.0
                    _tot_gb = _tot_mib / 1024.0
                    _pct = (100.0 * _used_mib / _tot_mib) if _tot_mib > 0 else 0.0
                    return f"GPU: {_util:.0f}% | VRAM: {_used_gb:.1f}/{_tot_gb:.1f} GB ({_pct:.0f}%) | {_temp}C"
            except Exception:
                pass
            return "GPU: n/a"

        def _snapshot_gz_catalogs() -> None:
            with CATALOG_LOCK:
                _ents = prompt_spec.read_json_file(LIVE_ENTITIES_PATH) or []
                _tops = prompt_spec.read_json_file(LIVE_TOPICS_PATH) or []
            prompt_spec.write_json_atomic(ENTITIES_GZ, _ents)
            prompt_spec.write_json_atomic(TOPICS_GZ, _tops)

        def _process_one(_conv: dict) -> tuple[str, int, str, bool, int, int]:
            if _abort_event.is_set():
                return "aborted", int(_conv["conversation_id"]), "", False, 0, 0
            _cid = int(_conv["conversation_id"])
            _text = str(_conv.get("conversation_text") or "")

            # Stage 1: Mizan gatekeeper
            _p_yes, _ = mizan_check(_text)
            if _p_yes < MIZAN_THRESHOLD:
                _empty_resp = {"new_entities": [], "new_topics": [], "claims": []}
                return (
                    "pruned",
                    _cid,
                    json.dumps({"conversation_id": _cid, "response": _empty_resp}, ensure_ascii=False),
                    False,
                    0,
                    0,
                )

            # Stage 2 (ParsBERT+RapidFuzz + Diba-Embed) -> Stage 3 (Gemma 4)
            _parsed_or_err, _used_fallback, _is_deferred = gemma_complete(_cid, _text)
            if _is_deferred:
                return (
                    "deferred",
                    _cid,
                    json.dumps({"conversation_id": _cid, **_parsed_or_err}, ensure_ascii=False),
                    _used_fallback,
                    0,
                    0,
                )

            _final_resp, _n_ent, _n_top = sync_catalog_and_remap(_parsed_or_err)
            return (
                "ok",
                _cid,
                json.dumps({"conversation_id": _cid, "response": _final_resp}, ensure_ascii=False),
                _used_fallback,
                _n_ent,
                _n_top,
            )

        _pbar = _tqdm(total=len(PENDING_CONVS), desc="Pipeline", unit="conv", position=0)
        _gpu_bar = _tqdm(total=0, desc="GPU     ", bar_format="{desc} | {postfix}", position=1)
        _gpu_bar.set_postfix_str(_query_gpu_stats())

        def _gpu_monitor_loop() -> None:
            while not _stop_gpu_mon.wait(1.0):
                _gpu_bar.set_postfix_str(_query_gpu_stats())

        _gpu_thread = threading.Thread(target=_gpu_monitor_loop, daemon=True)
        _gpu_thread.start()

        _resp_f = open(RESPONSES_JSONL, "a", encoding="utf-8")
        _def_f = open(DEFERRED_JSONL, "a", encoding="utf-8")
        _fail_f = open(FAILED_JSONL, "a", encoding="utf-8")

        try:
            _max_in_flight = CONCURRENCY * 4
            _conv_iter = iter(PENDING_CONVS)
            _in_flight: dict = {}

            with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as _pool:
                for _ in range(min(_max_in_flight, len(PENDING_CONVS))):
                    _nxt = next(_conv_iter, None)
                    if _nxt is None:
                        break
                    _in_flight[_pool.submit(_process_one, _nxt)] = _nxt

                while _in_flight:
                    _done_set, _ = concurrent.futures.wait(
                        _in_flight.keys(),
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for _fut in _done_set:
                        _src_conv = _in_flight.pop(_fut)
                        try:
                            _kind, _cid, _line, _used_fb, _add_e, _add_t = _fut.result()
                        except Exception as _exc:
                            _kind = "failed"
                            _cid = int(_src_conv["conversation_id"])
                            _line = json.dumps(
                                {"conversation_id": _cid, "error": repr(_exc)},
                                ensure_ascii=False,
                            )
                            _used_fb, _add_e, _add_t = False, 0, 0

                        if _kind != "aborted":
                            with _write_lock:
                                if _kind in ("ok", "pruned"):
                                    _resp_f.write(_line + "\n")
                                    _resp_f.flush()
                                    _fsync_counter[0] += 1
                                    if _fsync_counter[0] % 100 == 0:
                                        os.fsync(_resp_f.fileno())
                                    if _fsync_counter[0] % 500 == 0:
                                        _snapshot_gz_catalogs()
                                elif _kind == "deferred":
                                    _def_f.write(_line + "\n")
                                    _def_f.flush()
                                elif _kind == "failed":
                                    _fail_f.write(_line + "\n")
                                    _fail_f.flush()

                            RUN_SUMMARY[_kind] += 1
                            if _used_fb:
                                RUN_SUMMARY["schema_fallbacks"] += 1
                            RUN_SUMMARY["new_entities"] += _add_e
                            RUN_SUMMARY["new_topics"] += _add_t

                            _pbar.update(1)
                            _pbar.set_postfix_str(
                                f"ok={RUN_SUMMARY['ok']} pruned={RUN_SUMMARY['pruned']} "
                                f"def={RUN_SUMMARY['deferred']} fail={RUN_SUMMARY['failed']} "
                                f"fb={RUN_SUMMARY['schema_fallbacks']} "
                                f"ents+={RUN_SUMMARY['new_entities']} tops+={RUN_SUMMARY['new_topics']}"
                            )

                            # Abort fast if startup Stage 3 items uniformly fail with zero extractions
                            if RUN_SUMMARY["ok"] == 0 and RUN_SUMMARY["failed"] >= 5:
                                _abort_event.set()
                                raise RuntimeError(
                                    f"Aborting early: first {RUN_SUMMARY['failed']} conversations all failed. "
                                    f"Inspect {FAILED_JSONL}."
                                )

                        if not _abort_event.is_set():
                            _nxt = next(_conv_iter, None)
                            if _nxt is not None:
                                _in_flight[_pool.submit(_process_one, _nxt)] = _nxt
        finally:
            _stop_gpu_mon.set()
            _gpu_thread.join(timeout=2.0)
            for _fh in (_resp_f, _def_f, _fail_f):
                try:
                    _fh.flush()
                    os.fsync(_fh.fileno())
                    _fh.close()
                except Exception:
                    pass
            _snapshot_gz_catalogs()
            _pbar.close()
            _gpu_bar.close()
            cleanup_llama_servers()

        print("Pipeline finished:", RUN_SUMMARY)

    return (RUN_SUMMARY,)


@app.cell
def _(
    DEFERRED_JSONL,
    ENTITIES_GZ,
    FAILED_JSONL,
    LIVE_ENTITIES_PATH,
    LIVE_TOPICS_PATH,
    RESPONSES_JSONL,
    RESULTS_TAR,
    RUN_SUMMARY,
    TOPICS_GZ,
    gzip,
    os,
    prompt_spec,
    shutil,
    tarfile,
):
    """Cell 5: Sync catalogs and package results_for_local_db.tar.gz for 4_restore_to_db.py."""
    _ents = prompt_spec.read_json_file(LIVE_ENTITIES_PATH) or []
    _tops = prompt_spec.read_json_file(LIVE_TOPICS_PATH) or []
    prompt_spec.write_json_atomic(ENTITIES_GZ, _ents)
    prompt_spec.write_json_atomic(TOPICS_GZ, _tops)

    _responses_gz = RESPONSES_JSONL.with_suffix(".jsonl.gz")
    if RESPONSES_JSONL.exists():
        _tmp_gz = _responses_gz.with_suffix(".gz.tmp")
        with open(RESPONSES_JSONL, "rb") as _src, gzip.open(_tmp_gz, "wb", compresslevel=6) as _dst:
            shutil.copyfileobj(_src, _dst)
        os.replace(_tmp_gz, _responses_gz)

    _archive_items = [
        (_responses_gz, "offline_pipeline/artifacts/responses.jsonl.gz"),
        (ENTITIES_GZ, "offline_pipeline/artifacts/entities.json.gz"),
        (TOPICS_GZ, "offline_pipeline/artifacts/topics.json.gz"),
    ]
    for _opt_path, _arcname in (
        (DEFERRED_JSONL, "offline_pipeline/artifacts/deferred.jsonl"),
        (FAILED_JSONL, "offline_pipeline/artifacts/failed.jsonl"),
    ):
        if _opt_path.exists() and _opt_path.stat().st_size > 0:
            _archive_items.append((_opt_path, _arcname))

    _tmp_tar = RESULTS_TAR.with_suffix(".tar.gz.tmp")
    with tarfile.open(_tmp_tar, "w:gz") as _tf:
        for _src_p, _arc in _archive_items:
            if _src_p.exists():
                _tf.add(_src_p, arcname=_arc)
    os.replace(_tmp_tar, RESULTS_TAR)

    _size_mb = RESULTS_TAR.stat().st_size / 1e6
    print(
        f"Packaged -> {RESULTS_TAR} ({_size_mb:.2f} MB) | "
        f"entities={len(_ents):,}, topics={len(_tops):,}, run={RUN_SUMMARY}"
    )

    return ()


if __name__ == "__main__":
    app.run()
