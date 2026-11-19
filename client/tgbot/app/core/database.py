"""
Tortoise-ORM configuration and lifecycle helpers.
"""

from tortoise import Tortoise

from app.core.config import settings

TORTOISE_ORM = {
    "connections": {
        "default": settings.db_url,
        "ai_data": settings.ai_db_url,
    },
    "apps": {
        "tgbot": {
            "models": [
                "app.models.user",
                "app.models.query_log",
                "app.models.conversation",
                "aerich.models",
            ],
            "default_connection": "default",
        },
    },
}


async def init_db() -> None:
    """Call on bot startup."""
    await Tortoise.init(config=TORTOISE_ORM)
    await Tortoise.generate_schemas(safe=True)


async def close_db() -> None:
    """Call on bot shutdown."""
    await Tortoise.close_connections()
