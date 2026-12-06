# Extract Conversation Claims — AI Studio (Gemma 4 26B) Docker Pipeline

Separated, containerized claim-extraction pipeline built for **Google AI Studio (`gemma-4-26b-a4b-it`)** (~14k RPD). Leaves the original [`extract_claims.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/extract_claims.py) and [`offline_pipeline/`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline) completely untouched.

## Architecture

- **No Mizan pruning**: All non-empty conversations are processed directly.
- **Stage 1 — Top-N Entity Retrieval (Local CPU)**:
  - **ParsBERT NER** ([`ner_service/app.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims%20AI%20Studio/ner_service/app.py)): Dedicated CPU container running `HooshvareLab/bert-fa-zwnj-base-ner` (`POST http://parsbert-ner:8000/extract`).
  - **Diba-Embed** (`http://diba-embed:8080/v1/embeddings`): Reuses the existing CPU `diba-embed` container from [`client/backend/docker-compose.yaml`](file:///home/mousiol/Projects/qut_semantic_qa/client/backend/docker-compose.yaml).
  - **RapidFuzz + Exact Substring + Cosine Fusion**: Selects Top-N (`TOP_N_ENTITIES=60`) entities so prompts stay compact and inside context/TPM limits, stepping down `(TOP_N, 25, 10, 0)` if a conversation is unusually long.
- **Stage 2 — Extraction (Google AI Studio)**:
  - [`extract_claims_ai_studio.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims%20AI%20Studio/extractor/extract_claims_ai_studio.py) sends concurrent requests (`EXTRACTION_CONCURRENCY=16`, configurable) to `gemma-4-26b-a4b-it`, with shared `429` cooldown, optional `RPM`/`TPM` pacing, `MAX_REQUESTS=14000` daily budget, and automatic `json_schema` -> `json_object` compatibility fallback.
  - Rate-limited / quota-exhausted (`429`) conversations are **not** marked failed; they stay pending for the next day's run.
- **Stage 3 — PostgreSQL & Redis**:
  - Connects over the shared external **`infra`** Docker network to `postgres` (`datasets`), `redis`, and `diba-embed`.
  - Persists claims, entities, topics, confidence links, and `source_messages` M2M atomically, and immediately embeds newly created entities into the live vector index + `.npz` cache.

## Quick Start

1. Ensure the backend stack in [`client/backend/docker-compose.yaml`](file:///home/mousiol/Projects/qut_semantic_qa/client/backend/docker-compose.yaml) is running (`postgres`, `redis`, `diba-embed`, and the `infra` network).

2. Create `.env` from `.env.example` and set your `GEMINI_API_KEY`:
   ```bash
   cd "one_time_scripts/Extract conversation claims AI Studio"
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY
   ```

3. Build and start the CPU NER container, then run a dry-run test on 3 conversations:
   ```bash
   docker compose up -d --build parsbert-ner
   docker compose run --rm claim-extractor --limit 3 --dry-run --verbose
   ```

4. Run the full extraction (stops cleanly when daily budget/quota is reached, or set `EXTRACTION_SLEEP_ON_QUOTA_SECONDS=86400` in `.env` for hands-free multi-day execution):
   ```bash
   docker compose up --build claim-extractor
   ```

5. Retry only failed conversations (if any non-quota errors occurred):
   ```bash
   docker compose run --rm claim-extractor --retry-failed
   ```
