# Offline GPU Pipeline (Minimal Network Transfer)

This folder (`offline_pipeline/`) splits conversation claim extraction into four steps so only compact, conversation-dependent data and final responses cross slow network links, while **all prompts, schema, normalization, turn mapping, and DB semantics remain strictly identical to [`extract_claims.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/extract_claims.py)**.

## Files

| Component | Where it runs | External Deps | Purpose |
| :--- | :--- | :--- | :--- |
| [`prompt_spec.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/prompt_spec.py) | Shared (Local + GPU) | Stdlib only | Canonical `SYSTEM_PROMPT`, `EXTRACTION_JSON_SCHEMA`, normalization, transcript formatter, JSON parser, `.gz` I/O |
| [`1_export_conversations.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/1_export_conversations.py) | Local DB machine | Tortoise / Postgres | Exports unextracted non-empty transcripts to minified JSON(`.gz`) + seeds `entities.json` & `topics.json` |
| [`2_generate_prompts.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/2_generate_prompts.py) | Remote GPU machine | Stdlib only | Expands minified JSON into JSONL(`.gz`) with shared header + `{conversation_id, system_prompt, user_prompt}` templates (using placeholders for entities & topics) |
| [`catalog_helpers.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/catalog_helpers.py) | Remote GPU machine | Stdlib only | Exports **3 functions**: `get_prompt`, `create_entity`, `create_topic` |
| [`3_run_gemma_26b.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/3_run_gemma_26b.py) | Remote GPU machine (`molab` / CLI) | `vllm` or `transformers>=5.5.0` | Sequential (`concurrency=1`) Gemma 4 26B-A4B runner with `gpu_transfer_bundle.tar.gz` unpacking, Step 2 auto-gen, crash-safe resume, and `.tar.gz` packaging |
| [`molab_gemma_26b_notebook.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/molab_gemma_26b_notebook.py) | `molab.marimo.io` (RTX PRO 6000 Blackwell) | `marimo` + `vllm` | Self-contained straight-code marimo notebook using `vllm` (`google/gemma-4-26B-A4B-it`) + `catalog_helpers` |
| [`molab_gemma_26b_llamacpp_notebook.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/molab_gemma_26b_llamacpp_notebook.py) | `molab.marimo.io` (RTX PRO 6000 Blackwell) | `llama-server` + `huggingface_hub` | Self-contained straight-code marimo notebook using prebuilt CUDA `llama.cpp` (`unsloth/gemma-4-26B-A4B-it-GGUF`, `CONCURRENCY=16`) + `catalog_helpers` |
| [`molab_gemma_e2b_notebook.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/molab_gemma_e2b_notebook.py) | `molab.marimo.io` (RTX PRO 6000 Blackwell) | `llama-server` + `huggingface_hub` | High-throughput `CONCURRENCY=64` marimo notebook using `unsloth/gemma-4-E2B-it-GGUF` (`BF16`), HTTP keep-alive, uncompressed live catalog, and live GPU/VRAM `tqdm` bar |
| [`molab_gemma_pipeline_notebook.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/molab_gemma_pipeline_notebook.py) | `molab.marimo.io` (RTX PRO 6000 Blackwell) | `llama-server` + `transformers` + `rapidfuzz` | 3-stage streaming `CONCURRENCY=24` pipeline: Mizan-v3-3B gatekeeper -> ParsBERT NER + RapidFuzz + local Diba-Embed Top-N entity retrieval -> Gemma 4 (`26B-A4B`) with reordered prompt prefix & `json_object` + strict `json_schema` retry |
| [`colab_gemma_pipeline_notebook.ipynb`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/colab_gemma_pipeline_notebook.ipynb) | Google Colab (T4 / L4 / A100 / H100) | `llama-server` + `transformers` + `rapidfuzz` | Google Colab `.ipynb` clone of the exact 3-stage streaming pipeline (`Mizan-v3-3B` -> `ParsBERT NER + RapidFuzz + Diba-Embed` -> lowest-parameter `Gemma 4 E2B-it`) with `/content/` + Google Drive lookup and VRAM-aware quant/concurrency |
| [`4_restore_to_db.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/4_restore_to_db.py) | Local DB machine | Tortoise / Postgres + Pydantic | Reconciles temp `entities.json` & `topics.json` with ID remapping, re-derives `source_turns -> Message.id` from Postgres, and commits claims + `source_messages` M2M |

---

## End-to-End Transfer Workflow

### Step 1 — Local DB Export
```bash
.venv/bin/python "one_time_scripts/Extract conversation claims/offline_pipeline/1_export_conversations.py" \
    --out-dir "one_time_scripts/Extract conversation claims/offline_pipeline/artifacts" \
    --gzip
```
Transfer the `offline_pipeline/` folder plus `artifacts/conversations_min.json.gz`, `artifacts/entities.json.gz`, and `artifacts/topics.json.gz` (or plain `.json` without `--gzip`) to the GPU machine.

### Step 2 — Generate Full Prompt Templates on GPU Machine
```bash
python 2_generate_prompts.py \
    --input artifacts/conversations_min.json.gz \
    --output artifacts/prompts.jsonl.gz
```
- Line 1 has `"record_type": "header"` containing `json_schema`, `response_format`, `placeholders`, and `default_generation_params` (`temperature=0.1`, `max_tokens=4096`).
- Lines 2..N contain `{"conversation_id", "system_prompt", "user_prompt"}` with `"__EXISTING_ENTITIES_PLACEHOLDER__"` and `"__EXISTING_TOPICS_PLACEHOLDER__"`.

### Step 3 — Use `catalog_helpers.py` Inside Remote Inference / Jupyter Script
Public API (`__all__ = ["get_prompt", "create_entity", "create_topic"]`):

```python
from catalog_helpers import create_entity, create_topic, get_prompt

# 1. Inject latest temp entities & topics into a row dict (or user_prompt string)
filled = get_prompt(row, "artifacts/entities.json.gz", "artifacts/topics.json.gz")
# filled["system_prompt"] and filled["user_prompt"] match extract_claims.py byte-for-byte.

# 2. Persist newly extracted entities/topics (deduplicated + normalized, exact DB semantics)
ent = create_entity(
    "artifacts/entities.json.gz",
    canonical_name="دکتر فیروزی",
    entity_type="professor",
    description="استاد دانشکده برق",
)

# Two-pass order recommended when ingesting model `new_topics`:
#   Pass 1: create all topic nodes (`create_topic(..., name=..., description=...)`)
#   Pass 2: link parents (`create_topic(..., name=..., parent_topic_id=..., parent_topic_name=...)`)
topic = create_topic(
    "artifacts/topics.json.gz",
    name="exam_difficulty",
    description="میزان سختی امتحانات",
    parent_topic_name="exams",
)
```

> **Note for Future Jupyter Runner:** Save model outputs to `responses.jsonl(.gz)` with `{"conversation_id": <int>, "response": <raw completion or parsed dict>}` (or `<conversation_id>.json` per conversation), keep execution sequential (`concurrency=1`) so each prompt sees entities/topics created by earlier turns, and obey context limits without truncating `conversation_text` (see `prompt_spec.estimate_payload_tokens` & `prompt_spec.is_context_length_error`).

### Step 4 — Restore Back on Local DB Machine
Copy back `responses.jsonl` (or responses folder) + `entities.json` + `topics.json`, then dry-run or restore:

```bash
# Dry-run validation first (checks JSON parsing, ID remapping, and DB source_turns resolution):
.venv/bin/python "one_time_scripts/Extract conversation claims/offline_pipeline/4_restore_to_db.py" \
    --responses "path/to/responses.jsonl" \
    --entities-file "path/to/entities.json" \
    --topics-file "path/to/topics.json" \
    --dry-run --verbose

# Commit to PostgreSQL:
.venv/bin/python "one_time_scripts/Extract conversation claims/offline_pipeline/4_restore_to_db.py" \
    --responses "path/to/responses.jsonl" \
    --entities-file "path/to/entities.json" \
    --topics-file "path/to/topics.json"
```
