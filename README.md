<p align="center">
  <img src="assets/banner.jpg" alt="QUT Semantic QA Banner" width="100%">
</p>

<h1 align="center">QUT Semantic QA</h1>

<p align="center">
  <strong>Persian Conversational RAG, Knowledge Graph Extraction &amp; Resilient Multi-Model LLM Infrastructure</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12 | 3.13">
  <img src="https://img.shields.io/badge/PostgreSQL-18%20%2B%20pgvector-336791?style=flat-square&logo=postgresql&logoColor=white" alt="PostgreSQL 18 + pgvector">
  <img src="https://img.shields.io/badge/FastAPI-Async%20Services-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/aiogram-v3%20Telegram%20Bot-26A5E4?style=flat-square&logo=telegram&logoColor=white" alt="aiogram v3">
  <img src="https://img.shields.io/badge/TaskIQ-Redis%20Workers-DC382D?style=flat-square&logo=redis&logoColor=white" alt="TaskIQ + Redis">
  <img src="https://img.shields.io/badge/Docker-Compose%20Infra-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Compose">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License"></a>
</p>

---

**QUT Semantic QA** is an end-to-end Persian semantic search, conversational question-answering, and knowledge extraction platform built over a real university student community Telegram archive (**114,127 messages** across **46,483 conversations**).

Naive single-message RAG fails on noisy group chats: answers are scattered across reply chains, unthreaded follow-ups lack explicit reply links, and vector similarity alone frequently conflates similarly named professors or courses. QUT Semantic QA solves this by reconstructing full discussion threads, inferring missing cross-message links via multi-signal graph scoring, pruning false positives with a dedicated decision model, and delivering grounded, citation-rich answers through an asynchronous Telegram bot backed by locally hosted quantized LLMs and a fault-tolerant OpenAI-compatible LLM proxy.

---

## Key Numbers & Dataset Scale

| Metric | Value | Notes |
|---|---:|---|
| **Raw Messages Ingested** | `114,127` | `85,470` threaded reply messages + `28,657` standalone messages |
| **Normalized Vectors Indexed** | `111,025` | `1024`-dim `float32` (`Diba-Embed`), indexed with `pgvector` HNSW |
| **Unique Conversations** | `46,483` | `17,826` reply-root threads (length 2–91, avg 4.79) + `28,657` standalone |
| **Candidate Relations Scored** | `552,902` | Generated via 5-minute causal sliding window (avoiding ~6.96B `O(N²)` pairs) |
| **Inferred Graph Expansion** | `+27,206` links | Expanded `13,235` conversations (`114,127` → `141,333` message memberships) |

---

## System Architecture

```mermaid
flowchart TB
    User(["Telegram User"]) -->|"Ask Question (/ask)"| Bot["tgbot (aiogram v3 + FSM)"]
    Bot -->|"Enqueue .kiq()"| Redis[("Redis 7 Broker & Cache")]
    Redis -->|"Consume Tasks"| Worker["tgbot-worker (TaskIQ)"]

    subgraph QA["5-Stage Conversational QA Pipeline"]
        direction LR
        S1["1. Query Embed (Diba-Embed)"] --> S2["2. Vector Search (pgvector HNSW)"]
        S2 --> S3["3. Thread Reconstruction (reply_root_id)"]
        S3 --> S4["4. Decision Pruning (Mizan-v3-3B)"]
        S4 --> S5["5. Answer Synthesis (IbnSina-3B / Cloud LLM)"]
    end

    Worker --> QA
    S1 -->|"POST /v1/embeddings"| Diba["diba-embed (llama.cpp CPU)"]
    S2 -->|"Cosine Distance <=>"| PG[("PostgreSQL 18 + pgvector")]
    S3 -->|"Chronological Thread"| PG
    S4 -->|"POST /v1/systemone"| Mizan["mizan-decider (llama.cpp CPU)"]
    S5 -->|"POST /v1/chat/completions"| Proxy["llm-proxy (FastAPI Gateway)"]
    Proxy -->|"SSE / Failover / TPM Pacing"| Models["ibnsina-chat / OpenAI / OpenRouter / Gemini"]
    Worker -->|"Rich HTML Blockquote Reply"| User

    subgraph Ops["Management, Observability & Migration"]
        Nginx["Nginx Reverse Proxy (HTTPS + Basic Auth)"] --> Dash["TaskIQ Dashboard (/taskiq/)"]
        Nginx --> ProxyUI["LLM Proxy Dashboard (/proxy/)"]
        Nginx --> Mig["Data Migration API (/data-migration/)"]
        Explorer["Workflow Explorer UI (RTL Web App)"] --> QA
    end

    Worker -.->|"PipelineDashboardMiddleware"| Dash
```

---

## Core Capabilities

### 1. 5-Stage Conversational RAG Pipeline
Instead of stuffing isolated top-`K` message snippets into a prompt, [`qa_pipeline.py`](client/tgbot/app/services/qa_pipeline.py) and [`workflow.py`](client/backend/pipeline/workflow.py) execute a five-stage workflow:
1. **Query Vectorization:** Embeds the incoming Persian/English query into a 1024-dimensional normalized vector via `Dibachain/Diba-Embed` (`Q8_0` on `llama.cpp`).
2. **HNSW Vector Retrieval:** Queries PostgreSQL 18 (`pgvector`) using cosine distance (`embedding <=> query`) to fetch top candidate messages.
3. **Chronological Thread Reconstruction:** Resolves each hit's `reply_root_id` and reconstructs the complete conversation in chronological order with sender attribution and reply-to structure.
4. **Anti-Hallucination Decision Pruning:** Evaluates reconstructed threads concurrently through `Nimruz/Mizan-v3-3B` (`/v1/systemone`) with strict Persian entity/professor name-matching instructions, rejecting threads about similarly named people or content-free follow-ups.
5. **Persona-Aligned Answer Synthesis:** Generates helpful, conversational answers via `ibnsina-llm/ibnsina-3b` (`Q8_0`) or external OpenAI-compatible/Bedrock endpoints, formatted with native Telegram HTML `<blockquote>` citations and graceful fallback responses if generation fails.

### 2. Persian Text Normalization & Graph Reconstruction (`one_time_scripts/`)
- **Non-Destructive Persian Normalization:** Preserves raw `text` as source of truth while populating `normalized_text` (`NFKC` Unicode normalization, Arabic-to-Persian character mapping `ي/ى→ی` and `ك→ک`, whitespace normalization, `<URL>`/`<USER>` masking) and deliberately retaining `ZWNJ`, `ZWJ` emoji sequences, and expressive character elongations.
- **Reply-Root Resolution:** Memoized transitive parent traversal with cycle detection unifies deep reply chains into `reply_root_id` threads.
- **Multi-Signal Cross-Message Inference:** Uses a 5-minute causal sliding temporal window to avoid `O(N²)` blowup and scores candidate `MessageRelation` pairs across:
  - **Temporal Proximity:** Exponential decay $\exp(-\Delta t / \tau)$ with $\tau = 300\text{s}$.
  - **Semantic Similarity:** Batched in-database `pgvector` cosine similarity without transferring vectors to Python.
  - **LLM Topical Relatedness:** 6-level (`0–5`) topical scoring via `Mizan-v3-3B` (local `llama.cpp`, serverless **Modal** Nvidia L4 `Q8_0`/`bfloat16` with memory snapshots, and concurrent proxy-rotated API workers).
- **Weighted Graph Expansion:** Fuses normalized temporal, semantic, and topic scores to attach unthreaded messages to existing conversations.

### 3. Hybrid Knowledge Graph & Claim Extraction
Structured extraction pipelines populate normalized PostgreSQL tables (`ConversationClaim` with 1024-d vector embeddings, `ConversationEntity`, and hierarchical `snake_case` `ConversationTopic`):
- **AI Studio Docker Pipeline ([`README`](one_time_scripts/Extract%20conversation%20claims%20AI%20Studio/README.md)):** Combines a CPU **ParsBERT NER** FastAPI microservice (`HooshvareLab/bert-fa-zwnj-base-ner`), `RapidFuzz`, exact substring matching, and `Diba-Embed` cosine similarity to retrieve Top-N relevant entities (with adaptive budget step-down `60 → 25 → 10 → 0`), feeding `gemma-4-26b-a4b-it` via `llm-proxy`.
- **Offline & GPU Notebook Pipelines ([`Offline Pipeline.md`](one_time_scripts/Extract%20conversation%20claims/offline_pipeline/Offline%20Pipeline.md)):** Bandwidth-minimized 4-step export/prompt/inference/restore workflow plus **Marimo** (`molab`) & **Google Colab** 3-stage streaming pipelines (`Mizan-v3-3B` gatekeeper → `ParsBERT NER + RapidFuzz + Diba-Embed` → `Gemma 4 26B-A4B` / `Gemma 4 E2B-it` on `vLLM` and CUDA `llama-server`).
- **Crash-Safe & Non-Truncating Execution:** Script-aware token estimation (~3.2 chars/token ASCII, ~1.5 chars/token Persian) defers oversized threads without truncating context, backed by Redis `SET`/`HASH` state tracking and atomic checkpoints (`.tmp` + `fsync` + `.bak` + JSONL journal replay).

### 4. Fault-Tolerant OpenAI-Compatible LLM Proxy (`client/proxy-server/`)
A standalone FastAPI gateway (`llm-proxy`) designed for reliable multi-key and multi-provider LLM orchestration:
- **Multi-Key Pooling & 60s Sliding-Window Pacing:** Expands multi-line/comma-separated keys per provider section, performs script-aware token pre-estimation, enforces local TPM/RPM limits, and reconciles actual prompt/completion token usage post-response (including SSE streams).
- **Sticky & Balanced HTTP Proxy Rotation:** Supports per-section HTTP proxy pools (`1:1` exclusive binding when proxies ≥ keys, balanced assignment otherwise) and rotates away from failing transport proxies without penalizing healthy API keys.
- **Smart Failure Classification & Failover:** Differentiates short-term `429` TPM rate limits (exponential backoff), daily `RPD` quota exhaustion (extended cooldown), `407` proxy auth errors, and `401/403` key invalidation.
- **Audit Logging & Live Dashboard:** Persists every attempt (latency, tokens, key/proxy hints, status, error payloads) in PostgreSQL and provides a single-file management UI at `/proxy/`.

### 5. Async Bot, Observability & Bulk Data Migration
- **Decoupled Bot & Worker (`client/tgbot/`):** `aiogram` v3 handles Telegram FSM flows, user upserts, and multi-conversation history (`tgbot` DB), dispatching heavy QA tasks over Redis to horizontally scalable `TaskIQ` workers (`--scale tgbot-worker=N`).
- **TaskIQ Dashboard + Custom Middleware:** Captures both fatal failures and graceful fallback warnings (`PipelineDashboardMiddleware`) in a dedicated `taskiq_dashboard` database exposed behind Nginx Basic Auth at `/taskiq/`.
- **Resumable Chunked Migration (`client/backend/data-migration/`):** FastAPI + `asyncpg` ingestion API (`INSERT ... ON CONFLICT DO UPDATE` via `unnest` and `executemany` with `$N::vector` / `$N::jsonb` casts) paired with a client-side checkpointed uploader (`migrate.py`).
- **Interactive Pipeline Explorer (`client/frontend/index.html`):** RTL Persian web UI for inspecting step-by-step latencies, vector hits, reconstructed threads, and decider verdicts.

---

## Models & Runtimes

| Model | Role | Spec / Quantization | Runtime / Serving |
|---|---|---|---|
| [**Dibachain/Diba-Embed**](https://huggingface.co/Dibachain/Diba-Embed) | Persian/English dense embeddings | ~0.6B, `1024`-dim, `Q8_0` / `float32` | `llama.cpp` CPU container (`--pooling last`) & Colab GPU |
| [**Nimruz/Mizan-v3-3B**](https://huggingface.co/Nimruz/Mizan-v3-3B) | Thread pruning & topic scoring (`/v1/systemone`) | 3B, `Q8_0` / `bfloat16` | `llama.cpp` CPU container & Modal Nvidia L4 |
| [**ibnsina-llm/ibnsina-3b**](https://huggingface.co/ibnsina-llm/ibnsina-3b) | Local Persian answer generation | 3B, `Q8_0` | `llama.cpp` CPU container (OpenAI schema) |
| [**HooshvareLab/bert-fa-zwnj-base-ner**](https://huggingface.co/HooshvareLab/bert-fa-zwnj-base-ner) | Persian Named Entity Recognition | ParsBERT base (CPU) | FastAPI microservice (`parsbert-ner`) |
| **Gemma 4 (`26B-A4B-it` / `E2B-it`)** | Structured claim, entity & topic extraction | OpenAI JSON Schema | Google AI Studio (via `llm-proxy`), `vLLM`, CUDA `llama-server` |

---

## Repository Structure

```text
qut_semantic_qa/
├── assets/                          # Project banner & QSQ brand identity logos
├── client/
│   ├── backend/
│   │   ├── docker-compose.yaml      # Core stack: postgres (pg18+pgvector), redis, nginx,
│   │   │                            #   mizan-decider, diba-embed, ibnsina-chat, llm-proxy,
│   │   │                            #   data-migration, aerich-upgrade, certbot
│   │   ├── data-migration/          # FastAPI + asyncpg bulk upsert API
│   │   ├── init-db/                 # Auto-creates tgbot, taskiq_dashboard, llm_proxy DBs
│   │   ├── migrations/              # Aerich migrations for `datasets` schema
│   │   ├── nginx/                   # Reverse proxy config (HTTPS, Basic Auth, Certbot)
│   │   ├── pipeline/                # Core workflow, CLI search & Web Explorer server
│   │   ├── scripts/migrate-to-server/ # Resumable chunked DB migration client
│   │   └── src/models.py            # Tortoise ORM models & custom VectorField(1024)
│   ├── frontend/
│   │   ├── docker-compose.yaml      # TaskIQ Dashboard container
│   │   ├── index.html               # RTL Persian Pipeline Workflow Explorer UI
│   │   └── proxy.html               # LLM Proxy Manager Dashboard UI
│   ├── proxy-server/                # OpenAI-compatible multi-key & HTTP-proxy gateway
│   ├── tgbot/                       # aiogram v3 bot + TaskIQ worker + Aerich migrations
│   └── docs/                        # Service-level architecture & deployment guides
└── one_time_scripts/                # Data ingestion, normalization, embedding, graph
                                     #   scoring, Modal serving, proxy checker, & claim extraction
```

---

## Quick Start

### 1. Start Core Infrastructure & Local Models
The `client/backend` stack initializes the shared `infra` Docker network, PostgreSQL 18 (`pgvector`) with four isolated databases (`datasets`, `tgbot`, `taskiq_dashboard`, `llm_proxy`), Redis 7, Nginx, `llm-proxy`, `data-migration`, and the local CPU `llama.cpp` inference containers (`diba-embed`, `mizan-decider`, `ibnsina-chat`).

```bash
cd client/backend

# Required by the data-migration service in docker-compose.yaml
echo "DATA_MIGRATION_AUTH_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')" > .env

# Configure basic auth credentials for /taskiq/ and /proxy/ if not already present
cp -n nginx/.htpasswd.example nginx/.htpasswd

docker compose up -d --build
```

> **Note:** Local services (`postgres` on `:5432`, `redis` on `:6379`, `ibnsina-chat` on `:8080`, `data-migration` on `:8100`, `llm-proxy` on `:8200`) bind exclusively to `127.0.0.1` while communicating internally over the `infra` network.

### 2. Configure & Start the Telegram Bot + Worker
```bash
cd ../tgbot
cp .env.example .env
# Edit .env and set BOT_TOKEN (plus optional external CHAT_URL / CHAT_MODEL / DECIDER_URL)

docker compose up -d --build

# First-time setup: initialize/apply tgbot database schema
bash scripts/init_migrations.sh
# Or for existing migrations:
# docker compose run --rm tgbot aerich upgrade
```

Scale workers horizontally anytime:
```bash
docker compose up -d --scale tgbot-worker=4
```

### 3. Start the TaskIQ Monitoring Dashboard
```bash
cd ../frontend
docker compose up -d
```
Access the dashboard behind Nginx at `https://<your-host>/taskiq/` (or configure HTTP/SSL in [`client/backend/nginx/nginx.conf`](client/backend/nginx/nginx.conf)), and the **LLM Proxy Manager** at `https://<your-host>/proxy/` (or `http://127.0.0.1:8200/` locally).

### 4. Interactive CLI & Web Workflow Explorer (Optional)
Run step-by-step search, thread reconstruction, and decider debugging against an endpoint serving `/v1/embeddings` and `/v1/systemone` (e.g., via `COLAB_URL` or `--url`):
```bash
# CLI interactive search
python client/backend/pipeline/semantic_search.py --url https://<your-endpoint-url>

# Web Workflow Explorer UI (http://localhost:8000)
python client/backend/main.py
```

---

## Documentation

| Guide | Description |
|---|---|
| [`client/docs/README.md`](client/docs/README.md) | Client services documentation index |
| [`client/docs/backend/README.md`](client/docs/backend/README.md) | `diba-embed`, `mizan-decider`, `ibnsina-chat`, Nginx & security architecture |
| [`client/docs/tgbot/README.md`](client/docs/tgbot/README.md) | Telegram bot setup, `.env` model scenarios & worker scaling |
| [`client/docs/tgbot/database_and_migrations.md`](client/docs/tgbot/database_and_migrations.md) | `tgbot` schema isolation & Aerich migration workflow |
| [`client/docs/frontend/README.md`](client/docs/frontend/README.md) | TaskIQ Dashboard configuration |
| [`client/backend/data-migration/README.md`](client/backend/data-migration/README.md) | Chunked `asyncpg` bulk ingestion API |
| [`one_time_scripts/README.md`](one_time_scripts/README.md) | Full offline NLP, graph construction & scoring pipeline (Persian) |
| [`one_time_scripts/Build conversations/Build Conversations.md`](one_time_scripts/Build%20conversations/Build%20Conversations.md) | Reply-root grouping & weighted relation expansion metrics |
| [`one_time_scripts/Extract conversation claims AI Studio/README.md`](one_time_scripts/Extract%20conversation%20claims%20AI%20Studio/README.md) | ParsBERT NER + RapidFuzz + Gemma 4 via `llm-proxy` |
| [`one_time_scripts/Extract conversation claims/offline_pipeline/Offline Pipeline.md`](one_time_scripts/Extract%20conversation%20claims/offline_pipeline/Offline%20Pipeline.md) | Low-bandwidth GPU & Marimo/Colab 3-stage claim extraction |

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
