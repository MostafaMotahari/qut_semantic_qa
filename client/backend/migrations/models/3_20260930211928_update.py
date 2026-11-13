from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        ALTER TABLE "message" ADD "normalized_text" TEXT;"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        ALTER TABLE "message" DROP COLUMN "normalized_text";"""


MODELS_STATE = (
    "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"
    "Hisp+Yypsqf3aN9jZKfyq4+807s9d/AKOBK9w="
)
