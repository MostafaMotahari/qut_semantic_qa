from app.config import settings

TORTOISE_ORM = {
    "connections": {
        "default": settings.tortoise_db_url,
    },
    "apps": {
        "models": {
            "models": ["app.models"],
            "default_connection": "default",
        },
    },
}
