# TgBot Database & Aerich Migrations Guide

This guide details the database architecture, schema isolation, and migration workflows for the `tgbot` service using **Tortoise ORM** and **Aerich**.

---

## 1. Architecture & Schema Isolation

The Telegram Bot stack uses its own dedicated PostgreSQL database on the shared PostgreSQL instance, completely isolated from `datasets` (backend QA vectors) and `taskiq_dashboard` (task metrics).

| Property | Value | Notes |
| :--- | :--- | :--- |
| **Database Name** | `tgbot` | Configured via `DB_NAME` in `client/tgbot/app/core/config.py` |
| **Schema** | `public` | Default PostgreSQL schema; all tables reside under `tgbot.public.*` |
| **Host / Port** | `postgres:5432` | Internal hostname on the `infra` Docker network |
| **Credentials** | `postgres / postgres` | Configured via environment variables (`DB_USER`, `DB_PASSWORD`) |
| **ORM / Driver** | Tortoise ORM + `asyncpg` | Connection format: `asyncpg://user:pass@host:port/tgbot` |

### Database Models

All models belong to the `"tgbot"` app and map directly to `public` schema tables:

| Model | Table Name | Description |
| :--- | :--- | :--- |
| `TgBotUser` | `tgbot_user` | Persists Telegram users, handles, activity status |
| `QueryLog` | `query_log` | Audit log of submitted user questions, status, and task IDs |
| `Conversation` | `conversation` | Chat sessions grouping conversation messages |
| `Message` | `conversation_message` | Multi-turn dialog messages (`user`, `assistant`, `system`) |
| `Aerich` | `aerich` | Aerich schema version tracking table |

---

## 2. Automatic Schema Creation (Development)

In `client/tgbot/app/core/database.py`, the startup lifecycle helper executes:

```python
async def init_db() -> None:
    await Tortoise.init(config=TORTOISE_ORM)
    await Tortoise.generate_schemas(safe=True)
```

When `tgbot` starts up (`python main.py`), `generate_schemas(safe=True)` automatically creates any missing tables in `tgbot.public`. 

> [!NOTE]
> `generate_schemas(safe=True)` only creates tables that do not exist yet; it will **not** alter existing columns or apply schema diffs. For evolving database schemas in production, use **Aerich**.

---

## 3. Versioned Migrations with Aerich (Production)

Aerich is configured in `client/tgbot/pyproject.toml`:

```toml
[tool.aerich]
tortoise_orm = "app.core.database.TORTOISE_ORM"
location = "./migrations"
src_folder = "./."
```

### A. First-Time Initialisation
If Aerich has not been initialized yet on the database:

```bash
# From client/tgbot/ directory:
bash scripts/init_migrations.sh
```

Or manually using Docker Compose:
```bash
docker compose -f client/tgbot/docker-compose.yaml run --rm tgbot \
  sh -c "aerich init -t app.core.database.TORTOISE_ORM --location ./migrations && aerich init-db"
```

This creates the initial migration file under `client/tgbot/migrations/models/` and creates the `aerich` version tracking table in `tgbot.public`.

---

### B. Daily Migration Workflow

Whenever you add, modify, or delete fields in `client/tgbot/app/models/`:

#### 1. Generate a Migration
Generate a new SQL migration file by comparing the models against current database state:

```bash
docker compose -f client/tgbot/docker-compose.yaml run --rm tgbot \
  aerich migrate --name "describe_change"
```
*Example:*
```bash
docker compose -f client/tgbot/docker-compose.yaml run --rm tgbot \
  aerich migrate --name "add_user_settings_field"
```
A new migration file (e.g. `1_20261118120000_add_user_settings_field.py`) will appear in `client/tgbot/migrations/models/`. **Commit this file to git.**

#### 2. Apply the Migration
Apply all pending migrations to the database:

```bash
docker compose -f client/tgbot/docker-compose.yaml run --rm tgbot \
  aerich upgrade
```

#### 3. Rollback a Migration (If Needed)
Roll back the latest applied migration:

```bash
docker compose -f client/tgbot/docker-compose.yaml run --rm tgbot \
  aerich downgrade
```

#### 4. Inspect Migration History
View applied and pending migrations:

```bash
docker compose -f client/tgbot/docker-compose.yaml run --rm tgbot \
  aerich history
```

View the latest applied version:
```bash
docker compose -f client/tgbot/docker-compose.yaml run --rm tgbot \
  aerich heads
```

---

## 4. Verifying the Database on Postgres

To verify from the server terminal that the tables exist in the `public` schema of `tgbot`:

```bash
docker compose -f client/backend/docker-compose.yaml exec postgres \
  psql -U postgres -d tgbot -c "\dt public.*"
```

Expected output:
```text
               List of relations
 Schema |         Name         | Type  |  Owner   
--------+----------------------+-------+----------
 public | aerich               | table | postgres
 public | conversation         | table | postgres
 public | conversation_message | table | postgres
 public | query_log            | table | postgres
 public | tgbot_user           | table | postgres
```
