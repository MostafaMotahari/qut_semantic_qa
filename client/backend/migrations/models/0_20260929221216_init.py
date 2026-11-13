from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        CREATE TABLE IF NOT EXISTS "user" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "title" VARCHAR(512),
    "from_id" VARCHAR(512) NOT NULL
);
CREATE TABLE IF NOT EXISTS "message" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "msg_type" VARCHAR(256) NOT NULL,
    "date" TIMESTAMPTZ NOT NULL,
    "date_unixtime" VARCHAR(64) NOT NULL,
    "edited" TIMESTAMPTZ,
    "edited_unixtime" VARCHAR(64),
    "text" TEXT,
    "text_entities" JSONB,
    "forwarded_from" VARCHAR(512) NOT NULL,
    "forwarded_from_id" VARCHAR(512) NOT NULL,
    "like_reactions" INT NOT NULL,
    "dislike_reactions" INT NOT NULL,
    "heart_reactions" INT NOT NULL,
    "poll" JSONB,
    "reply_to_message_id" INT REFERENCES "message" ("id") ON DELETE CASCADE,
    "user_id" INT REFERENCES "user" ("id") ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS "contact" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "first_name" VARCHAR(512),
    "last_name" VARCHAR(512),
    "phone_number" VARCHAR(512),
    "message_id" INT REFERENCES "message" ("id") ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS "aerich" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "version" VARCHAR(255) NOT NULL,
    "app" VARCHAR(100) NOT NULL,
    "content" JSONB NOT NULL
);"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        """


MODELS_STATE = (
    "eJztmlFv2zYQgP+KoKcUyApbs93Cb67rrFkbe0i0regwELRE20Qk0iWpxkbn/z6QkiyJkh"
    "xJS7NY0Jt9vKOojzze8ajvpk9d5PHXU0oEdIQ5Nr6bBPrIHBt606Vhwu02aZACAZee0nVS"
    "SksuWNjXCnocXRqmi7jD8FZgSsyxQQLPk0LqcMEwWSeigOCvAQKCrpHYIGaOjb/+vjRMTF"
    "y0Qzz+u70HK4w8NzNY7MpnKzkQ+62SXRNxpRTl05bAoV7gk0R5uxcbSo7amKjhrxFBDAok"
    "uxcskMOXo4teNH6jcKSJSjjElI2LVjDwROp1lyCRmQDMFza4m9kAmDUAOZRIuJgIrt5+LY"
    "fwk9UfvBm8/Xk0eHtpmGqYR8mbQ/joBExoqPDMbfOg2qGAoYZinEBdYcYFUP9ycKcbyIrp"
    "Zq00ylwwnXLMNIU5gnikHKskmJOl9RycfbgDHiJrsTHHxrBvnaD6x+R2+mFyezHsW6/kIy"
    "mDTugj86jJCtsk+gS1BxuQzhh1oCuB3m4oQYAE/hKxOqx1uw53Jdw+4hyuEai1P2eNHt+n"
    "z4D0E+zUMvat7gs36ghYHvEVZQivyUe0V6SvCReQOEX7RRTtb5KezovwIV5EsTQZIoMPx4"
    "xBW1uUABd5SITOP7mbTt7PTEV6CZ37B8hckEEuW6hFNclRN9/kW74ugQSuFR/5InLYGvqC"
    "HCw1K+U5WGoRdDnYWXn2qRzM5+sQT41YlbZpFKdyiP/v7TMTqKzhqEKgsoaj0kCl2rKByo"
    "WigPF7KJDAPirmHNtojN3I6HX84wyJnwBsX9/M7uzJzW+ye5/zr54iNbFnssVS0r0mvdDn"
    "4tiJ8ee1/cGQf40vi/lM4aRcrJl6YqJnfzHlmGAgKCD0AUA3zSQWx6Lc1IKA4F08F1X9KG"
    "fYQmcaDSr40mhQ6kqyKetJyMWSRU1fSqyewJteZm7SCmcK56mROxWYtu8U9fT+JNBO5DHb"
    "aFeSWcX6bWB7ynNmn+2M08QML24mn19lHOfTYv5LrJ5iPv20eFfAGiAisMCI56H/ereYl0"
    "PPGOq7GHaE8Y/hYX6Gp9cTsyCJnJ4FHbi2J8kO9FlYUSaPU8gFK0b9WrXHnGULQ/YPKdRk"
    "yRXWa6piL67bdOTLSr/4HgGGoCPHVrDplB6h84aNSmWNkPde9HE6lftj3phvoW2HWEe8QZ"
    "CJRoALLDu8Ot4t9bw6mUis3yUgzRMQhrbeHggKGl1flFh39xj5xR1wxOrBTVl0QB+9GNKX"
    "YndD9PgNUYn7Fl8V6Yv5CQD/HnXTTrop/617+ZaQTn1ulIX9LjK8+niLPKjeoZRz6sOmdq"
    "DOhbDCGkYdRK3z9cOPvMBVjltwexs7dPnVbbxzdPe2ZxV4T93bCiy8WtXxo0Eb6rbPUbBq"
    "UKbqilNVKOfyySohOUqWuoDzjAFnghh2NkUhJ2o5GXRgotOFnbaEnW+I8cjDqu6KKZMW7o"
    "rWcFjpY6HhiY+FhnrskU5Vg3Ck3kK6/V6vAt1+r1dKV7Vl6crTHSIFp7vyomfK5D/VPV8a"
    "7ecofNYI908fzA7/AttB0bg="
)
