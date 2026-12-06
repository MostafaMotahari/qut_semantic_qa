from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        CREATE TABLE IF NOT EXISTS "conversation" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "reply_root_id" INT UNIQUE REFERENCES "message" ("id") ON DELETE SET NULL
);
        CREATE TABLE IF NOT EXISTS "conversation_message" (
    "conversation_id" INT NOT NULL REFERENCES "conversation" ("id") ON DELETE CASCADE,
    "message_id" INT NOT NULL REFERENCES "message" ("id") ON DELETE CASCADE,
    UNIQUE ("conversation_id", "message_id")
);
        CREATE INDEX IF NOT EXISTS "idx_conversation_message_message_id" ON "conversation_message" ("message_id");"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        DROP INDEX IF EXISTS "idx_conversation_message_message_id";
        DROP TABLE IF EXISTS "conversation_message";
        DROP TABLE IF EXISTS "conversation";"""


MODELS_STATE = (
    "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"
    "f/ARulWMM="
)
