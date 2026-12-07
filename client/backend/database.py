import os

TORTOISE_ORM = {
    "connections": {
        "default": os.environ.get(
            "DATABASE_URL",
            "postgresql://postgres:postgres@localhost:5432/datasets",
        )
    },
    "apps": {
        "models": {
            "models": [
                "src.models",
            ],
            "default_connection": "default",
        },
    },
}
