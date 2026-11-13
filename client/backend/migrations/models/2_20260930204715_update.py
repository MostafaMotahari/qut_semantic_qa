from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        CREATE TABLE IF NOT EXISTS "messagerelation" (
    "id" BIGSERIAL NOT NULL PRIMARY KEY,
    "semantic_score" DOUBLE PRECISION,
    "temporal_score" DOUBLE PRECISION,
    "topic_score" DOUBLE PRECISION,
    "source_id" INT NOT NULL REFERENCES "message" ("id") ON DELETE CASCADE,
    "target_id" INT NOT NULL REFERENCES "message" ("id") ON DELETE CASCADE,
    CONSTRAINT "uid_messagerela_source__9e440f" UNIQUE ("source_id", "target_id")
);
        CREATE INDEX IF NOT EXISTS "idx_message_date_cc4cb3" ON "message" ("date");"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        DROP INDEX IF EXISTS "idx_message_date_cc4cb3";
        DROP TABLE IF EXISTS "messagerelation";"""


MODELS_STATE = (
    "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"
    "/emb3+A5afr+Q="
)
