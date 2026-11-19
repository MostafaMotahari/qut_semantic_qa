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

| Variable | Default | Description |
|---|---|---|
| `BOT_TOKEN` | *(required)* | Telegram Bot API token |
| `DB_HOST` | `postgres` | Postgres hostname (container name on `infra`) |
| `DB_PORT` | `5432` | |
| `DB_USER` | `postgres` | |
| `DB_PASSWORD` | `postgres` | |
| `DB_NAME` | `tgbot` | Separate DB from the semantic-QA `mydb` |
| `REDIS_HOST` | `redis` | Redis hostname (container name on `infra`) |
| `REDIS_PORT` | `6379` | |
| `REDIS_PASSWORD` | *(empty)* | Optional Redis AUTH password |
| `TASKIQ_CONCURRENCY` | `20` | Async jobs per worker process |
| `BACKEND_API_URL` | `http://backend:8000` | Semantic QA API base URL |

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
