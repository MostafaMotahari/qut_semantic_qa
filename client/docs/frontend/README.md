# Frontend — TaskIQ Dashboard

## Overview

The `frontend` compose stack hosts the **TaskIQ Dashboard** — a broker-agnostic
web UI for monitoring and managing background tasks produced by the `tgbot` worker.

| URL | Service | Authentication |
|---|---|---|
| `http://<host>/dashboard/` | TaskIQ Dashboard UI | **HTTP Basic Auth** (`admin` / `admin` by default) |

The dashboard persists task history in its own `taskiq_dashboard` PostgreSQL database
(auto-created on first boot of the backend/postgres container).

---

## Architecture Position

```
client/
├── backend/
│   └── docker-compose.yaml   ← owns: postgres, redis, `infra` network
│       init-db/
│           01_create_tgbot_db.sh
│           02_create_taskiq_dashboard_db.sh   ← creates taskiq_dashboard DB
├── tgbot/
│   └── docker-compose.yaml   ← tgbot + tgbot-worker (joins infra)
│       app/core/broker.py    ← DashboardMiddleware wired here
└── frontend/
    └── docker-compose.yaml   ← taskiq-dashboard (joins infra)
```

The `tgbot-worker` broker has `DashboardMiddleware` attached, which POSTs
task lifecycle events (enqueued, started, finished, failed) to the dashboard API.

---

## Environment Variables (frontend/docker-compose.yaml)

| Variable | Default | Description |
|---|---|---|
| `TASKIQ_DASHBOARD__STORAGE_TYPE` | `postgres` | Storage backend |
| `TASKIQ_DASHBOARD__POSTGRES__HOST` | `postgres` | Postgres container on `infra` |
| `TASKIQ_DASHBOARD__POSTGRES__DATABASE` | `taskiq_dashboard` | Dedicated DB |
| `TASKIQ_DASHBOARD__API__TOKEN` | `changeme` | Shared secret with `DashboardMiddleware` |

> [!IMPORTANT]
> `TASKIQ_DASHBOARD__API__TOKEN` in `frontend/docker-compose.yaml` **must match**
> `TASKIQ_DASHBOARD_TOKEN` in `client/tgbot/.env`. Both default to `changeme` —
> change this in production.

---

## Quickstart

```bash
# 1. Start infra (postgres + redis + infra network) — if not already running
cd client/backend && docker compose up -d

# 2. Start the TaskIQ Dashboard
cd client/frontend && docker compose up -d

# 3. Open the UI
open http://localhost:8080
```

The dashboard will auto-create its schema on first run.

---

## Scaling / Production Notes

- Change the `TASKIQ_DASHBOARD__API__TOKEN` to a strong random secret.
- Put the dashboard behind a reverse proxy (nginx/Caddy) if exposing externally.
  Set `TASKIQ_DASHBOARD__API__ROOT_PATH=/taskiq-dashboard/` if running at a sub-path.
- The `taskiq_dashboard` DB is on the shared Postgres instance — back it up together
  with `mydb` and `tgbot`.
