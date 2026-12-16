# Deduplicate `ConversationEntity` Records

Combines duplicate extracted entities across the entire PostgreSQL `datasets` database (for example `خانم فرنام`, `دکتر فرنام`, `استاد فرنام`, `فرنام`) into a single surviving entity — always selecting the entity with the **higher `claim_count`** as the winner, reconciling all `conversationentityclaim` edges with `MAX(confidence)`, and saving a full pre-merge backup in `./runs/` with zero new database tables.

---

## How It Works

1. **Stage 1 (`Tier 1 Auto-Safe`):**
   - Exact normalized duplicates (Arabic/Persian letter normalization, `۱/یک/1`, ZWNJ, punctuation).
   - Safe course prefix matches (`درس ریاضی ۱` == `ریاضی یک`), keeping labs (`آزمایشگاه ...`) and workshops (`کارگاه ...`) separate.
   - Unambiguous person honorifics within person types (`دکتر فرنام`, `استاد فرنام`, `خانم فرنام`), blocking gender conflicts (`آقا` vs `خانم`) and ambiguous multi-person surnames (`دکتر علی محمدی` vs `دکتر رضا محمدی`).
2. **Stage 2 (Multi-Signal Blocking):**
   - Groups remaining gray-zone pairs via surname stem, character trigrams, RapidFuzz similarity, and optional `entities_vectors.json` cosine similarity.
3. **Stage 3 (Hybrid LLM + Decider Pruning):**
   - `LLMClusterVerifier` (`/v1/chat/completions`, e.g., `gemini-2.5-flash` via `llm-proxy`) adjudicates candidate blocks alongside actual attached `claim_text` examples and co-occurrence counts (splitting out distinct entities like course `معادلات فرنام` from professor `دکتر فرنام`).
   - `DeciderPruner` (`/v1/systemone` or `/v1beta/decisions` via `llm-proxy`) confirms/prunes each candidate against the winner using **`gemini-decision-1`**, **`jev`**, or **Mizan** at `--min-confidence` (default `0.90`).
4. **Stage 4 (Transactional Merge + Backup + Rollback):**
   - Writes `runs/backup_<timestamp>.json` **before** editing Postgres.
   - Atomically upserts `(winner_id, claim_id)` edges (`GREATEST(confidence)`), deletes loser `conversationentity` rows, and writes `runs/review_report_<timestamp>.md`.

---

## Running with Docker Compose

Run a preview first (`--dry-run`, optional):
```bash
cd "one_time_scripts/Deduplicate entities"
docker compose run --rm entity-deduplicator --dry-run
```

Run high-confidence deduplication & apply with automatic backup (default):
```bash
docker compose run --rm entity-deduplicator
```

Use `--build` on first run or after script updates (`LLM_MODEL=auto` and `DECIDER_MODEL=auto` auto-detect active models via `llm-proxy` `/v1/models`):
```bash
docker compose run --rm --build entity-deduplicator
```

Use Google `gemini-decision-1` + a specific chat model explicitly:
```bash
LLM_MODEL=gemini-3.1-flash-lite \
DECIDER_URL=http://llm-proxy:8000/v1/systemone \
DECIDER_MODEL=gemini-decision-1 \
docker compose run --rm --build entity-deduplicator
```

Or run in Decider-only mode (e.g. `jev` or `gemini-decision-1` without chat LLM):
```bash
DECIDER_MODEL=gemini-decision-1 \
docker compose run --rm --build entity-deduplicator --decider-only
```

Rollback any merge run completely using its backup JSON:
```bash
docker compose run --rm entity-deduplicator --rollback /app/runs/backup_YYYYMMDD_HHMMSS.json
```

After `--apply`, clear `tgbot-worker`'s stale entity disk cache and restart so deleted IDs drop cleanly:
```bash
docker exec tgbot-worker rm -f /app/.cache/qut_rag_catalog/entities_vectors.json
docker compose -f client/tgbot/docker-compose.yaml restart tgbot tgbot-worker
```
