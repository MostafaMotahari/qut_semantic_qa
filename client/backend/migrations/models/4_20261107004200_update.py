from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        ALTER TABLE "message" ADD COLUMN IF NOT EXISTS "reply_root_id" INT REFERENCES "message" ("id") ON DELETE CASCADE;
        CREATE INDEX IF NOT EXISTS "idx_message_reply_root_id" ON "message" ("reply_root_id");"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        DROP INDEX IF EXISTS "idx_message_reply_root_id";
        ALTER TABLE "message" DROP COLUMN IF EXISTS "reply_root_id";"""
