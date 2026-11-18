#!/usr/bin/env python3
"""
One-time data migration script.

Reads all rows from a local PostgreSQL database and sends them in
chunked POST requests to the data-migration API, which upserts them
into the server database.

RESUMABLE: progress is persisted to `migration_state.json` after every
successful chunk.  If the process is interrupted, re-run the script and
it picks up exactly where it left off.

Environment variables
─────────────────────
  SOURCE_DB_URL   Local Postgres DSN   (default: postgresql://postgres:postgres@localhost:5432/mydb)
  TARGET_API_URL  Data-migration API   (default: http://127.0.0.1:8100)
  AUTH_TOKEN       Bearer token         (required)

Usage
─────
  pip install -r requirements.txt
  export AUTH_TOKEN="your-secret"
  export TARGET_API_URL="http://your-server:8100"
  python migrate.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import asyncpg
import httpx

# ── Configuration ────────────────────────────────────────────────────────────

SOURCE_DB_URL = os.environ.get(
    "SOURCE_DB_URL",
    "postgresql://postgres:postgres@localhost:5432/mydb",
)
TARGET_API_URL = os.environ.get(
    "TARGET_API_URL",
    "http://127.0.0.1:8100",
).rstrip("/")
AUTH_TOKEN = os.environ.get("AUTH_TOKEN", "")
STATE_FILE = Path(__file__).parent / "migration_state.json"

# Chunk sizes per table.
# Messages are smaller because each can carry a 1024-dim vector (~12 KB JSON).
CHUNK_SIZES: dict[str, int] = {
    "users": 500,
    "messages": 100,
    "contacts": 500,
    "message_relations": 2000,
}

# Migration order — respects FK dependencies:
#   users → messages (FK user_id)
#   messages → contacts (FK message_id)
#   messages → message_relations (FK source_id, target_id)
TABLES = ["users", "messages", "contacts", "message_relations"]


# ── State (resumability) ────────────────────────────────────────────────────

def _blank_state() -> dict:
    return {
        table: {"last_id": 0, "sent": 0, "total": 0, "done": False}
        for table in TABLES
    } | {"sequences_reset": False}


def load_state() -> dict:
    if STATE_FILE.exists():
        saved = json.loads(STATE_FILE.read_text())
        # Merge with blank state so new tables don't crash old state files
        blank = _blank_state()
        for key in blank:
            if key not in saved:
                saved[key] = blank[key]
        return saved
    return _blank_state()


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")


# ── Conversion helpers ──────────────────────────────────────────────────────

def _parse_vector(text: str | None) -> list[float] | None:
    """
    Convert pgvector text format  ``[-0.034,0.053,...]``  → list[float].

    Returns None for NULL embeddings.
    """
    if text is None:
        return None
    return list(map(float, text.strip("[]").split(",")))


def _dt_iso(dt: datetime | None) -> str | None:
    """datetime → ISO-8601 string (what Pydantic expects over JSON)."""
    if dt is None:
        return None
    return dt.isoformat()


def _parse_json(val) -> dict | list | None:
    """Parse JSON string (from asyncpg jsonb column) into Python object."""
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except Exception:
            return None
    return val


# ── Progress display ────────────────────────────────────────────────────────

def _progress(table: str, sent: int, total: int, *, done: bool = False) -> None:
    pct = (sent / total * 100) if total else 100.0
    bar_len = 30
    filled = int(bar_len * min(sent, total) / total) if total else bar_len
    bar = "█" * filled + "░" * (bar_len - filled)
    mark = " ✓" if done else ""
    sys.stdout.write(
        f"\r  [{table:<20}] {bar}  {sent:>8,} / {total:<8,}  ({pct:5.1f}%){mark}"
    )
    sys.stdout.flush()
    if done:
        print()  # newline


# ── Per-table readers ───────────────────────────────────────────────────────
# Each reader returns a list[dict] ready to be JSON-serialised into the
# matching *Chunk schema that the backend expects.

async def _read_users(
    conn: asyncpg.Connection, last_id: int, limit: int,
) -> list[dict]:
    rows = await conn.fetch(
        """
        SELECT id, title, from_id
        FROM "user"
        WHERE id > $1
        ORDER BY id
        LIMIT $2
        """,
        last_id,
        limit,
    )
    return [dict(r) for r in rows]


async def _read_messages(
    conn: asyncpg.Connection, last_id: int, limit: int,
) -> list[dict]:
    rows = await conn.fetch(
        """
        SELECT id, msg_type, date, date_unixtime,
               edited, edited_unixtime,
               text, text_entities, normalized_text,
               embedding::text AS embedding,
               forwarded_from, forwarded_from_id,
               like_reactions, dislike_reactions, heart_reactions,
               poll,
               reply_to_message_id, user_id, reply_root_id
        FROM message
        WHERE id > $1
        ORDER BY id
        LIMIT $2
        """,
        last_id,
        limit,
    )
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        d["date"] = _dt_iso(d["date"])
        d["edited"] = _dt_iso(d["edited"])
        d["embedding"] = _parse_vector(d["embedding"])
        d["text_entities"] = _parse_json(d["text_entities"])
        d["poll"] = _parse_json(d["poll"])
        out.append(d)
    return out


async def _read_contacts(
    conn: asyncpg.Connection, last_id: int, limit: int,
) -> list[dict]:
    rows = await conn.fetch(
        """
        SELECT id, first_name, last_name, phone_number, message_id
        FROM contact
        WHERE id > $1
        ORDER BY id
        LIMIT $2
        """,
        last_id,
        limit,
    )
    return [dict(r) for r in rows]


async def _read_message_relations(
    conn: asyncpg.Connection, last_id: int, limit: int,
) -> list[dict]:
    rows = await conn.fetch(
        """
        SELECT id, source_id, target_id,
               semantic_score, temporal_score, topic_score
        FROM messagerelation
        WHERE id > $1
        ORDER BY id
        LIMIT $2
        """,
        last_id,
        limit,
    )
    return [dict(r) for r in rows]


# table name → (reader, API path, SQL table for COUNT)
_TABLE_CFG: dict[str, tuple] = {
    "users":             (_read_users,             "/ingest/users",             '"user"'),
    "messages":          (_read_messages,           "/ingest/messages",          "message"),
    "contacts":          (_read_contacts,           "/ingest/contacts",          "contact"),
    "message_relations": (_read_message_relations,  "/ingest/message-relations", "messagerelation"),
}


# ── Core migration loop ─────────────────────────────────────────────────────

async def _migrate_table(
    conn: asyncpg.Connection,
    client: httpx.AsyncClient,
    table: str,
    state: dict,
) -> None:
    ts = state[table]
    if ts["done"]:
        print(f"  [{table:<20}] already done — skipping")
        return

    reader, endpoint, sql_table = _TABLE_CFG[table]
    chunk_size = CHUNK_SIZES[table]

    # Cache total row count on first visit
    if ts["total"] == 0:
        row = await conn.fetchrow(f"SELECT COUNT(*) AS cnt FROM {sql_table}")
        ts["total"] = row["cnt"]
        save_state(state)

    total = ts["total"]
    if total == 0:
        ts["done"] = True
        save_state(state)
        print(f"  [{table:<20}] empty table — skipping")
        return

    sent = ts["sent"]
    last_id = ts["last_id"]
    _progress(table, sent, total)

    while True:
        rows = await reader(conn, last_id, chunk_size)
        if not rows:
            break

        # Send chunk to the API
        resp = await client.post(
            f"{TARGET_API_URL}{endpoint}",
            json={"rows": rows},
            timeout=180.0,
        )
        if resp.status_code != 200:
            print(
                f"\n  ✗ ERROR on {endpoint}  "
                f"HTTP {resp.status_code}: {resp.text[:300]}"
            )
            print("  Migration paused. Re-run to resume from this point.")
            sys.exit(1)

        # Update state
        last_id = rows[-1]["id"]
        sent += len(rows)
        ts["last_id"] = last_id
        ts["sent"] = sent
        save_state(state)

        _progress(table, sent, total)

    ts["done"] = True
    save_state(state)
    _progress(table, sent, total, done=True)


# ── Entry point ──────────────────────────────────────────────────────────────

async def main() -> None:
    if not AUTH_TOKEN:
        print("ERROR: Set the AUTH_TOKEN environment variable.")
        sys.exit(1)

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║           Data Migration  →  Server DB                     ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"  Source DB : {SOURCE_DB_URL}")
    print(f"  Target API: {TARGET_API_URL}")
    print()

    # ── Preflight: check API health ──────────────────────────────────────
    headers = {"Authorization": f"Bearer {AUTH_TOKEN}"}
    async with httpx.AsyncClient(headers=headers) as client:
        try:
            r = await client.get(f"{TARGET_API_URL}/health", timeout=10.0)
            if r.status_code != 200:
                print(f"  ✗ Health check failed (HTTP {r.status_code})")
                sys.exit(1)
        except httpx.ConnectError:
            print(f"  ✗ Cannot connect to {TARGET_API_URL}")
            sys.exit(1)
    print("  ✓ API health check passed\n")

    # ── Connect to source DB ─────────────────────────────────────────────
    conn = await asyncpg.connect(SOURCE_DB_URL)
    state = load_state()
    t0 = time.monotonic()

    try:
        async with httpx.AsyncClient(headers=headers) as client:
            for table in TABLES:
                await _migrate_table(conn, client, table, state)

            # ── Reset sequences ──────────────────────────────────────────
            if not state.get("sequences_reset"):
                sys.stdout.write("  Resetting PK sequences …")
                sys.stdout.flush()
                r = await client.post(
                    f"{TARGET_API_URL}/ingest/reset-sequences",
                    timeout=30.0,
                )
                if r.status_code == 200:
                    state["sequences_reset"] = True
                    save_state(state)
                    print(" ✓")
                else:
                    print(f" ✗ HTTP {r.status_code}: {r.text[:200]}")
            else:
                print("  Sequences already reset — skipping")

    finally:
        await conn.close()

    elapsed = time.monotonic() - t0
    m, s = divmod(int(elapsed), 60)
    print(f"\n  Done in {m}m {s}s")


if __name__ == "__main__":
    asyncio.run(main())
