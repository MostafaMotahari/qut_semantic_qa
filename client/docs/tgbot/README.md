# TGBot — Telegram Bot Service

## Overview

The `tgbot` service is the Telegram-facing layer of the QUT Semantic QA system.
It is composed of **two processes** built from a single Docker image:

| Container | Role |
|---|---|
| `tgbot` | Receives Telegram updates, upserts users, enqueues tasks |
| `tgbot-worker` | Consumes tasks from Redis, runs the QA pipeline, sends replies |

Both containers join the shared **`infra`** Docker network, which is owned by the backend stack.

---

## Directory Structure

```
client/tgbot/
├── Dockerfile
├── docker-compose.yaml         ← tgbot-only stack (joins external `infra` network)
├── .env.example                ← copy to .env and fill in secrets
├── main.py                     ← bot process entry-point
├── pyproject.toml              ← aerich config
├── requirements.txt
├── migrations/                 ← aerich migration files (committed to git)
│   └── models/
├── scripts/
│   └── init_migrations.sh      ← one-time aerich init helper
└── app/
    ├── bot.py                  ← Dispatcher factory
    ├── worker.py               ← taskiq worker entry-point
    ├── core/
    │   ├── config.py           ← Pydantic Settings (env-driven)
    │   ├── database.py         ← Tortoise-ORM config & lifecycle
    │   ├── broker.py           ← TaskIQ ListQueueBroker on Redis
    │   └── logging.py          ← structured stdout logging
    ├── models/
    │   ├── user.py             ← TgBotUser
    │   └── query_log.py        ← QueryLog (audit trail)
    ├── repositories/
    │   ├── user_repo.py
    │   └── query_log_repo.py
    ├── handlers/
    │   ├── common.py           ← /start, /help
    │   └── question.py         ← ask-flow FSM + cancel callback
    ├── middlewares/
    │   ├── user_upsert.py      ← auto-upsert TgBotUser on every update
    │   └── logging.py          ← per-update timing log
    ├── states/
    │   └── question.py         ← QuestionFlow FSM states
    ├── keyboards/
    │   └── main.py             ← ReplyKeyboard & cancel InlineKeyboard
    ├── tasks/
    │   └── qa_tasks.py         ← process_question task + broker hooks
    ├── filters/                ← custom aiogram filters (extend as needed)
    └── services/               ← business logic layer (extend as needed)
```

---

## Infrastructure Dependencies

```
client/
├── backend/
│   └── docker-compose.yaml   ← owns: postgres, redis, `infra` network
└── tgbot/
    └── docker-compose.yaml   ← joins: `infra` network (external)
```

> **Start order:** always bring up the backend stack first so the `infra` network and
> `postgres`/`redis` containers exist before the tgbot stack connects.

---

## Environment Variables

### Core Bot & Infrastructure

| Variable | Default | Description |
|---|---|---|
| `BOT_TOKEN` | *(required)* | Telegram Bot API token |
| `DB_HOST` | `postgres` | Postgres hostname (container name on `infra`) |
| `DB_PORT` | `5432` | Postgres port |
| `DB_USER` | `postgres` | Postgres user |
| `DB_PASSWORD` | `postgres` | Postgres password |
| `DB_NAME` | `tgbot` | Separate DB from the semantic-QA datasets DB |
| `AI_DB_HOST` | `postgres` | Datasets DB hostname for semantic retrieval |
| `AI_DB_NAME` | `datasets` | Datasets DB name holding archive messages |
| `REDIS_HOST` | `redis` | Redis hostname (container name on `infra`) |
| `REDIS_PORT` | `6379` | Redis port |
| `REDIS_PASSWORD` | *(empty)* | Optional Redis AUTH password |
| `TASKIQ_CONCURRENCY` | `20` | Async jobs per worker process |
| `TASKIQ_DASHBOARD_URL` | `http://taskiq-dashboard:8000` | TaskIQ dashboard service endpoint |
| `TASKIQ_DASHBOARD_TOKEN` | `changeme` | TaskIQ dashboard API token |
| `BACKEND_API_URL` | `http://backend:8000` | Semantic QA API base URL |

### AI Pipeline & Model Configuration

| Variable | Default | Aliases | Description |
|---|---|---|---|
| `TOP_N_RESULTS` | `5` | `TOP_N`, `VECTOR_SEARCH_LIMIT`, `SEARCH_TOP_N` | Number of top results to retrieve via pgvector cosine distance |
| `DIBA_EMBED_URL` | `http://diba-embed:8080/v1/embeddings` | — | Diba-Embed endpoint for query vectorization |
| `DIBA_EMBED_API_KEY` | *(empty / none)* | `EMBED_API_KEY`, `EMBEDDER_API_KEY` | Nullable API key for Diba (leave blank for local CPU container) |
| `DECIDER_URL` | `http://mizan-decider:8080/v1/systemone` | `DECIDER_MODEL_URL`, `MIZAN_DECIDER_URL`, `MIZAN_URL` | Decider choice model endpoint for pruning & name verification |
| `DECIDER_MODEL` | *(empty / none)* | `DECIDER_MODEL_NAME`, `MIZAN_DECIDER_MODEL`, `MIZAN_MODEL` | Model identifier sent in decider request payload (for external endpoints / multi-model servers) |
| `DECIDER_API_KEY` | *(empty / none)* | `DECIDER_MODEL_API_KEY`, `MIZAN_DECIDER_API_KEY` | Nullable API key for decider (leave blank for local CPU container) |
| `CHAT_URL` | `http://ibnsina-chat:8080/v1/chat/completions` | `CHAT_MODEL_URL`, `LLM_URL`, `TEXT_GEN_URL`, `IBNSINA_CHAT_URL` | Chat completion endpoint (OpenAI schema) for final answer generation |
| `CHAT_MODEL` | `ibnsina-3b` | `CHAT_MODEL_NAME`, `LLM_MODEL`, `IBNSINA_CHAT_MODEL` | Model identifier sent in the request payload |
| `CHAT_API_KEY` | *(empty / none)* | `CHAT_MODEL_API_KEY`, `LLM_API_KEY`, `TEXT_GEN_API_KEY`, `OPENAI_API_KEY`, `IBNSINA_CHAT_API_KEY` | Nullable API key for chat model (leave blank for local CPU container) |
| `API_KEY` | *(empty / none)* | `GLOBAL_API_KEY` | Global fallback API key applied to any pipeline stage without a dedicated key |

---

## Developer Guide: Configuring AI Models & Pipeline in `.env`

The QA pipeline is fully configurable via `client/tgbot/.env`. All endpoints follow standard schema conventions, and API keys are completely optional (nullable). When an API key is unset or blank, no authorization headers are sent, allowing local CPU containers to work out-of-the-box. When a key is supplied, standard `Authorization: Bearer <key>` is sent.

### Scenario 1: Default Local CPU Stack (Docker Containers)

When running all models locally inside the shared `infra` Docker network via docker-compose:

```bash
# client/tgbot/.env

# Search Depth
TOP_N_RESULTS=5

# Internal Model Endpoints (on shared Docker "infra" network)
DECIDER_URL=http://mizan-decider:8080/v1/systemone
DIBA_EMBED_URL=http://diba-embed:8080/v1/embeddings
CHAT_URL=http://ibnsina-chat:8080/v1/chat/completions
CHAT_MODEL=ibnsina-3b

# Leave API keys unset or commented out for local CPU containers (no keys needed)
# DIBA_EMBED_API_KEY=
# DECIDER_API_KEY=
# CHAT_API_KEY=
# API_KEY=
```

### Scenario 2: External LLM for Step 5 Answer Generation (e.g. OpenAI / OpenRouter)

If you want to run query embedding and decider pruning on local CPU containers, but offload the final text generation to any cloud LLM (OpenAI, OpenRouter, Groq, Anthropic proxy, etc.):

#### Option A: OpenAI (e.g. `gpt-4o-mini` or `gpt-4o`)
```bash
# Point chat endpoint to OpenAI
CHAT_URL=https://api.openai.com/v1/chat/completions
CHAT_MODEL=gpt-4o-mini
CHAT_API_KEY=sk-proj-YOUR_OPENAI_API_KEY

# Keep embedder and decider on local CPU containers
DIBA_EMBED_URL=http://diba-embed:8080/v1/embeddings
DECIDER_URL=http://mizan-decider:8080/v1/systemone
```

#### Option B: OpenRouter
```bash
CHAT_URL=https://openrouter.ai/api/v1/chat/completions
CHAT_MODEL=meta-llama/llama-3.1-8b-instruct
CHAT_API_KEY=sk-or-v1-YOUR_OPENROUTER_KEY
```

#### Option C: Groq / DeepSeek / Self-hosted vLLM
```bash
CHAT_URL=https://api.groq.com/openai/v1/chat/completions
CHAT_MODEL=llama-3.1-8b-instant
CHAT_API_KEY=gsk_YOUR_GROQ_KEY
```

### Scenario 3: External Decider Model & Custom Endpoint

If you want to offload Step 4 decider pruning to an external API (e.g. BeatAPI, cloud VM, or custom proxy endpoint) with a different model:

```bash
# External Decider Endpoint & Model
DECIDER_URL=https://api.beatapi.io/v1/systemone
DECIDER_MODEL=jev-1.13-free
DECIDER_API_KEY=your_decider_api_key
```

### Scenario 4: Tuning Search Depth (`TOP_N_RESULTS`)

The `TOP_N_RESULTS` variable governs how many raw candidate messages are retrieved from pgvector during Step 2 before passing them to thread reconstruction and decider pruning:

```bash
# Fast, tighter scope (default: 5 messages / ~2-3 conversation threads)
TOP_N_RESULTS=5

# Deeper search (retrieves more potential threads for broad questions)
TOP_N_RESULTS=10
```

> **Note on context limits:** Local CPU models like `ibnsina-3b` typically have a training context window of 2,048 tokens. The pipeline automatically trims context to the top 3 verified threads to prevent context overflow. Cloud models (OpenAI, OpenRouter) have much larger windows and handle larger prompts effortlessly.

### Scenario 5: Remote Colab / Cloudflare Tunnels (Global `API_KEY`)

If you host your models on Google Colab or behind a Cloudflare tunnel protected by an access token or shared secret:

```bash
# Set endpoints to your tunnel URLs
DIBA_EMBED_URL=https://embed.your-tunnel.org/v1/embeddings
DECIDER_URL=https://decider.your-tunnel.org/v1/systemone
# DECIDER_MODEL=mizan-v3-3b
CHAT_URL=https://chat.your-tunnel.org/v1/chat/completions

# Set the global fallback API key (automatically applied to all 3 pipelines)
API_KEY=your_shared_tunnel_token
```

> **Authentication Header Behavior:**
> When an API key is provided, the client sends `Authorization: Bearer <key>`. It does not include extraneous headers like `X-API-Key`, guaranteeing strict compatibility with OpenAI and OpenRouter APIs.

---

## TaskIQ Monitoring & Error Visibility

All background tasks are monitored via the TaskIQ Dashboard (`http://<server-ip>/dashboard/` or container `taskiq-dashboard:8000`).

- **Successful runs:** Marked as `Completed` (green). The full retrieval statistics, step latencies, and thread metadata are stored under the **Result** section in structured JSON.
- **Pipeline step failures & warnings:** Even when a step gracefully provides fallback delivery to the Telegram user (e.g., when the IbnSina container is slow or unreachable, but archive messages were still delivered), the step-level error is captured by [`PipelineDashboardMiddleware`](../../tgbot/app/core/broker.py) and recorded in TaskIQ's **Error** section in red for full operational visibility.
- **Fatal exceptions:** If embedding or database queries fail, the task registers as `Failure` in TaskIQ and logs the root cause directly under the **Error** tab.

---

## Quickstart

```bash
# 1. Start infrastructure (postgres + redis + infra network)
cd client/backend
docker compose up -d

# 2. Configure the bot
cp client/tgbot/.env.example client/tgbot/.env
# → edit .env: set BOT_TOKEN at minimum

# 3. Start the bot stack
cd client/tgbot
docker compose up -d --build

# 4. First-time only: initialise aerich & create DB schema
bash scripts/init_migrations.sh

# 5. Tail logs
docker compose logs -f tgbot tgbot-worker
```

---

## Database Migrations (aerich)

> For full details, see the dedicated [TgBot Database & Aerich Migrations Guide](./database_and_migrations.md).

The bot uses its own dedicated database (`tgbot`) and targets the `public` schema. Migrations live in `client/tgbot/migrations/` and are committed to git.

```bash
# Run inside the tgbot container:

# Generate a migration after changing a model
aerich migrate --name <descriptive_name>

# Apply pending migrations
aerich upgrade

# Show migration history
aerich history
```

Shortcut via docker compose (from `client/tgbot/`):

```bash
docker compose run --rm tgbot aerich migrate --name add_new_field
docker compose run --rm tgbot aerich upgrade
```

---

## Scaling Workers

```bash
# Run 4 worker replicas (each runs TASKIQ_CONCURRENCY async jobs)
docker compose up -d --scale tgbot-worker=4
```

---

## Adding a New Handler

1. Create `app/handlers/my_feature.py` with a `Router`.
2. Register it in [`app/bot.py`](../app/bot.py): `dp.include_router(my_feature.router)`.

## Adding a New Task

1. Add an `async def` decorated with `@broker.task` in `app/tasks/`.
2. Import the module in [`app/worker.py`](../app/worker.py) so it is discovered.
3. Call `.kiq(...)` from any handler or service to enqueue it.
