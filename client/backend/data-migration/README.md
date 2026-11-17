# Data Migration Backend

Standalone FastAPI service that accepts chunked JSON payloads and upserts
them directly into the QUT Semantic QA Postgres database.  Designed for
one-time (or repeated) bulk data transfer from one environment to another.

---

## Quick Start

```bash
# 1. Set a strong auth token
export DATA_MIGRATION_AUTH_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(48))")

# 2. Build & run (from client/backend/)
docker compose up -d --build data-migration

# 3. Health check
curl http://127.0.0.1:8100/health
```

The service is accessible locally at **`127.0.0.1:8100`** and externally through Nginx at:
**`https://qut.mousiol.ir/data-migration/`**

### Nginx Routing

The reverse proxy routes `/data-migration/` to the container:
- `https://qut.mousiol.ir/data-migration/health` → `GET /health`
- `https://qut.mousiol.ir/data-migration/ingest/users` → `POST /ingest/users`
- `https://qut.mousiol.ir/data-migration/ingest/messages` → `POST /ingest/messages`
- `https://qut.mousiol.ir/data-migration/ingest/contacts` → `POST /ingest/contacts`
- `https://qut.mousiol.ir/data-migration/ingest/message-relations` → `POST /ingest/message-relations`
- `https://qut.mousiol.ir/data-migration/ingest/reset-sequences` → `POST /ingest/reset-sequences`

`client_max_body_size` is set to `100M` and timeout to `300s` to support large vector chunks.

---

## Endpoints

| Method | Path | Auth | Body | Description |
|--------|------|------|------|-------------|
| `GET`  | `/health` | No | — | Liveness probe |
| `POST` | `/ingest/users` | Yes | `UserChunk` | Upsert into `user` table |
| `POST` | `/ingest/messages` | Yes | `MessageChunk` | Upsert into `message` table |
| `POST` | `/ingest/contacts` | Yes | `ContactChunk` | Upsert into `contact` table |
| `POST` | `/ingest/message-relations` | Yes | `MessageRelationChunk` | Upsert into `messagerelation` table |
| `POST` | `/ingest/reset-sequences` | Yes | — | Reset all PK sequences to current max |

**Auth:** Send `Authorization: Bearer <AUTH_TOKEN>` header.

**Body format:** Every ingest endpoint expects `{ "rows": [ ... ] }` where
each row is a flat dict matching the DB column names.

---

## Architecture

```
client/backend/data-migration/
├── main.py            # FastAPI app, auth, endpoints
├── schemas.py         # Pydantic models (one per DB table)
├── ingest.py          # Bulk upsert SQL logic
├── db.py              # asyncpg connection pool
├── Dockerfile
├── requirements.txt
└── .env.example
```

### Data flow per request

```
HTTP POST /ingest/messages  { "rows": [...] }
  → FastAPI validates against MessageChunk (Pydantic)
  → ingest.upsert_messages() runs INSERT ... ON CONFLICT DO UPDATE
  → Response: { "ingested": N }
```

All upserts are **idempotent** — re-sending the same chunk safely
overwrites with the latest values.

---

## How to Add a New Model

Follow these steps to add support for a new database table.

### 1. Add the Pydantic schema  (`schemas.py`)

Create a `*Row` model matching **every column** (use the actual DB column
names, not the ORM field names), and a `*Chunk` wrapper:

```python
class MyNewRow(BaseModel):
    id: int
    name: str
    value: float | None = None
    some_fk_id: int | None = None      # FK column name in DB

class MyNewChunk(BaseModel):
    rows: list[MyNewRow]
```

**Tips:**
- Use `str | None = None` for nullable `varchar` / `text` columns.
- Use `dict | list | None = None` for `jsonb` columns.
- Use `list[float] | None = None` for `vector` columns.
- Use `datetime` for `timestamp with time zone` columns.
- Always default nullable fields to `None`.

### 2. Add the upsert function  (`ingest.py`)

Write an `upsert_*` function.  Two patterns exist — pick the one that fits:

**Pattern A — `unnest` (fast, for simple types):**

Use when the table has no `vector` or complex casting needs.

```python
async def upsert_my_new(pool: "asyncpg.Pool", rows: list[MyNewRow]) -> int:
    if not rows:
        return 0
    sql = """
        INSERT INTO my_new_table (id, name, value, some_fk_id)
        SELECT n.id, n.name, n.value, n.some_fk_id
        FROM unnest($1::int[], $2::text[], $3::float8[], $4::int[])
            AS n(id, name, value, some_fk_id)
        ON CONFLICT (id) DO UPDATE
            SET name       = EXCLUDED.name,
                value      = EXCLUDED.value,
                some_fk_id = EXCLUDED.some_fk_id;
    """
    async with pool.acquire() as conn:
        await conn.execute(
            sql,
            [r.id for r in rows],
            [r.name for r in rows],
            [r.value for r in rows],
            [r.some_fk_id for r in rows],
        )
    return len(rows)
```

**Pattern B — `executemany` (for tables with `vector` / `jsonb` casts):**

Use when you need explicit SQL casts like `$N::vector` or `$N::jsonb`.
See `upsert_messages()` in `ingest.py` for the full example.

```python
async def upsert_my_new(pool: "asyncpg.Pool", rows: list[MyNewRow]) -> int:
    if not rows:
        return 0
    sql = """
        INSERT INTO my_new_table (id, name, embedding)
        VALUES ($1, $2, $3::vector)
        ON CONFLICT (id) DO UPDATE
            SET name      = EXCLUDED.name,
                embedding = EXCLUDED.embedding;
    """
    args = [
        (r.id, r.name, _vec_to_text(r.embedding))
        for r in rows
    ]
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.executemany(sql, args)
    return len(rows)
```

### 3. Add the endpoint  (`main.py`)

```python
from schemas import MyNewChunk
from ingest import upsert_my_new

@app.post("/ingest/my-new-table", dependencies=[Depends(verify_token)])
async def ingest_my_new_table(chunk: MyNewChunk):
    pool = await get_pool()
    n = await upsert_my_new(pool, chunk.rows)
    logger.info("Ingested %d my_new_table rows", n)
    return {"ingested": n}
```

### 4. Add the sequence reset  (`main.py`)

If the table has an auto-increment PK, add a line in `reset_sequences()`:

```python
"""SELECT setval('my_new_table_id_seq', COALESCE((SELECT MAX(id) FROM my_new_table), 1));"""
```

### 5. Rebuild the container

```bash
docker compose up -d --build data-migration
```

---

## Handling Special Column Types

| Postgres type | Pydantic field type | In `ingest.py` | SQL cast |
|---------------|-------------------|----------------|----------|
| `integer` / `bigint` | `int` | pass directly | — |
| `varchar(N)` / `text` | `str \| None` | pass directly | — |
| `float8` | `float \| None` | pass directly | — |
| `jsonb` | `dict \| list \| None` | `json.dumps(v)` | `$N::jsonb` |
| `vector(D)` | `list[float] \| None` | `_vec_to_text(v)` → `"[0.1,0.2,...]"` | `$N::vector` |
| `timestamptz` | `datetime` | pass directly (Pydantic handles ISO strings) | — |

---

## Migration Order

Foreign keys dictate the order in which tables must be populated:

1. **`user`** — no FKs
2. **`message`** — FK → `user`; self-FKs (`reply_to_message_id`, `reply_root_id`)
3. **`contact`** — FK → `message`
4. **`messagerelation`** — FK → `message` × 2
5. **Reset sequences** — so future ORM inserts get correct auto-increment IDs

If you add a new table, place it in this order according to its FK
dependencies.
