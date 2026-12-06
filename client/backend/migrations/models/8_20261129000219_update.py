from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        ALTER TABLE "conversationclaim" DROP COLUMN IF EXISTS "normalized_text";
        CREATE TABLE IF NOT EXISTS "conversation_claim_source_message" (
    "claim_id" INT NOT NULL REFERENCES "conversationclaim" ("id") ON DELETE CASCADE,
    "message_id" INT NOT NULL REFERENCES "message" ("id") ON DELETE CASCADE,
    UNIQUE ("claim_id", "message_id")
);
        CREATE INDEX IF NOT EXISTS "idx_conv_claim_src_msg_claim_id" ON "conversation_claim_source_message" ("claim_id");
        CREATE INDEX IF NOT EXISTS "idx_conv_claim_src_msg_message_id" ON "conversation_claim_source_message" ("message_id");"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        DROP INDEX IF EXISTS "idx_conv_claim_src_msg_message_id";
        DROP INDEX IF EXISTS "idx_conv_claim_src_msg_claim_id";
        DROP TABLE IF EXISTS "conversation_claim_source_message";
        ALTER TABLE "conversationclaim" ADD COLUMN IF NOT EXISTS "normalized_text" TEXT;"""


MODELS_STATE = (
    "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"
    "A0pbJRvPShob2LgOka0337k9nLf/QZSsY="
)
