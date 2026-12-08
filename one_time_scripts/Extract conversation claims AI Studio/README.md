# Extract Conversation Claims — AI Studio (Gemma 4 26B via LLM Proxy)

Separated, containerized claim-extraction pipeline built for **Google AI Studio (`gemma-4-26b-a4b-it`)** routed through [`client/proxy-server`](file:///home/mousiol/Projects/qut_semantic_qa/client/proxy-server) (`http://llm-proxy:8000`) to pool multiple API keys across projects with per-key 16K TPM pacing and `429` cooldown rotation. Leaves [`extract_claims.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/extract_claims.py) and [`offline_pipeline/`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline) completely untouched.

## Architecture

- **No Mizan pruning**: All non-empty conversations are processed directly.
- **Stage 1 — Top-N Entity Retrieval (Local CPU)**:
  - **ParsBERT NER** ([`ner_service/app.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims%20AI%20Studio/ner_service/app.py)): Dedicated CPU container running `HooshvareLab/bert-fa-zwnj-base-ner` (`POST http://parsbert-ner:8000/extract`).
  - **Diba-Embed** (`http://diba-embed:8080/v1/embeddings`): Reuses the existing CPU `diba-embed` container from [`client/backend/docker-compose.yaml`](file:///home/mousiol/Projects/qut_semantic_qa/client/backend/docker-compose.yaml).
  - **RapidFuzz + Exact Substring + Cosine Fusion**: Selects Top-N (`TOP_N_ENTITIES=60`) entities so prompts stay well within the 16K TPM budget, stepping down `(TOP_N, 25, 10, 0)` if a conversation is unusually long.
- **Stage 2 — Extraction via `llm-proxy` (`gemma-4-26b-a4b-it`)**:
  - [`extract_claims_ai_studio.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims%20AI%20Studio/extractor/extract_claims_ai_studio.py) sends concurrent requests (`EXTRACTION_CONCURRENCY=16`, configurable) to `http://llm-proxy:8000/v1/chat/completions`.
  - **`llm-proxy`** expands single or multi-line/comma-separated keys in `ProviderSection`, selects the least-loaded key under its 60s TPM window, puts any `429` key into independent cooldown (60s+ for TPM, 3600s for daily RPD), and rotates seamlessly to the next healthy key.
  - Rate-limited (`429`) items are **not** marked failed; they stay pending cleanly.
- **Stage 3 — PostgreSQL & Redis**:
  - Connects over the shared external **`infra`** Docker network to `postgres` (`datasets`), `redis`, `diba-embed`, and `llm-proxy`.

## Quick Start

1. Ensure [`client/backend/docker-compose.yaml`](file:///home/mousiol/Projects/qut_semantic_qa/client/backend/docker-compose.yaml) (including `postgres`, `redis`, `diba-embed`, and `llm-proxy`) is rebuilt and running:
   ```bash
   cd client/backend
   docker compose up -d --build llm-proxy
   ```

2. Add your Google AI Studio provider section in the `llm-proxy` dashboard (`/proxy/` or `POST http://127.0.0.1:8200/api/sections`):
   - **Name**: `ai-studio-gemma4`
   - **Target Model**: `gemma-4-26b-a4b-it`
   - **Base URL**: `https://generativelanguage.googleapis.com/v1beta/openai`
   - **API Key(s)**: Paste all friends' API keys (one per line or comma-separated)
   - **HTTP Proxy List**: Paste HTTP proxies (`http://user:pass@ip:port`, one per line) — mapped 1:1 per working key when `proxies >= keys`, or balanced across keys
   - **TPM Limit / Key (60s)**: `15500` (leaves slight headroom under Google's 16K TPM cap)
   - **429 Cooldown (s)**: `60`

3. Create `.env` from `.env.example` and start the CPU NER + extractor stack:
   ```bash
   cd "one_time_scripts/Extract conversation claims AI Studio"
   cp .env.example .env

   docker compose up -d --build parsbert-ner
   docker compose run --rm claim-extractor --limit 3 --dry-run --verbose
   docker compose up --build claim-extractor
   ```

4. Retry only failed conversations (if any non-quota errors occurred):
   ```bash
   docker compose run --rm claim-extractor --retry-failed
   ```
