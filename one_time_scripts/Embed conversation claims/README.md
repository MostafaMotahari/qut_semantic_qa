# Embed Conversation Claims (`conversationclaim.embedding`)

Containerized one-time backfill script that populates `conversationclaim.embedding` (`vector(1024)`) from `conversationclaim.claim_text` via the **`diba-embed`** container (`http://diba-embed:8080/v1/embeddings`) over the shared external **`infra`** Docker network defined in [`client/backend/docker-compose.yaml`](../../client/backend/docker-compose.yaml).

- **Passage convention:** Embeds `claim_text` directly without `DIBA_QUERY_PREFIX` (matching `client/docs/backend/README.md`).
- **Resumable & idempotent:** Processes only rows where `embedding IS NULL` using keyset pagination (`id > last_id`) unless `--force` is passed.
- **L2-normalized 1024-dim vectors:** Validates dimensionality and L2-normalizes before bulk `UPDATE ... FROM (VALUES ...)` persistence.

## Quick Start

1. Ensure `postgres` and `diba-embed` from [`client/backend/docker-compose.yaml`](../../client/backend/docker-compose.yaml) are running:
   ```bash
   cd client/backend
   docker compose up -d postgres diba-embed
   ```

2. Optionally copy `.env.example` to `.env`:
   ```bash
   cd "one_time_scripts/Embed conversation claims"
   cp .env.example .env
   ```

3. Smoke-test on 20 claims without writing to PostgreSQL:
   ```bash
   docker compose run --rm claim-embedder --limit 20 --dry-run
   ```

4. Populate all missing `conversationclaim.embedding` vectors and create the HNSW + composite graph indexes afterward:
   ```bash
   docker compose run --rm claim-embedder --create-indexes
   ```

5. Optional flags:
   - `--force`: Re-embed all claims, including rows that already have embeddings.
   - `--embed-batch-size 16 --concurrency 2`: Tune batch size and concurrency for `diba-embed`.
   - `--db-batch-size 256`: Number of claims fetched & updated per PostgreSQL transaction.
