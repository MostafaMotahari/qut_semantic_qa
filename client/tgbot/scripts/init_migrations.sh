#!/bin/bash
# Convenience script to initialise aerich migrations for the tgbot DB.
# Run once after `docker compose -f ../backend/docker-compose.yaml up -d`
# (infra stack must already be running).

set -e
cd "$(dirname "$0")/.."

echo "→ Initialising aerich migrations …"
docker compose run --rm tgbot \
  sh -c "aerich init -t app.core.database.TORTOISE_ORM --location ./migrations && aerich init-db"

echo "✓ Done. Migration files are in client/tgbot/migrations/."
