TORTOISE_ORM = {
    "connections": {
        "default": "postgresql://postgres:postgres@localhost:5432/datesets"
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
