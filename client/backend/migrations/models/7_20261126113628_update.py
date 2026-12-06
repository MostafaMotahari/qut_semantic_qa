from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        ALTER TABLE "conversationtopic" ADD "parent_id" INT;
        ALTER TABLE "conversationtopic" ADD CONSTRAINT "fk_conversa_conversa_e5a663bc" FOREIGN KEY ("parent_id") REFERENCES "conversationtopic" ("id") ON DELETE SET NULL;
        CREATE INDEX IF NOT EXISTS "idx_conversatio_parent__f7feed" ON "conversationtopic" ("parent_id");"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        DROP INDEX IF EXISTS "idx_conversatio_parent__f7feed";
        ALTER TABLE "conversationtopic" DROP CONSTRAINT IF EXISTS "fk_conversa_conversa_e5a663bc";
        ALTER TABLE "conversationtopic" DROP COLUMN "parent_id";"""


MODELS_STATE = (
    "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"
    "7IutMdy3P5i9/B/WL2BB"
)
