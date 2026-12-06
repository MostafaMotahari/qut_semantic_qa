from tortoise import BaseDBAsyncClient

RUN_IN_TRANSACTION = True


async def upgrade(db: BaseDBAsyncClient) -> str:
    return """
        CREATE TABLE IF NOT EXISTS "conversationentity" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "canonical_name" VARCHAR(512) NOT NULL,
    "entity_type" VARCHAR(128),
    "description" TEXT,
    CONSTRAINT "uid_conversatio_canonic_3de4f8" UNIQUE ("canonical_name", "entity_type")
);
CREATE INDEX IF NOT EXISTS "idx_conversatio_canonic_b09a29" ON "conversationentity" ("canonical_name");
CREATE INDEX IF NOT EXISTS "idx_conversatio_entity__47b4bc" ON "conversationentity" ("entity_type");
COMMENT ON TABLE "conversationentity" IS 'Canonical entity extracted by AI from conversations.';
        CREATE TABLE IF NOT EXISTS "conversationtopic" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "name" VARCHAR(512) NOT NULL UNIQUE,
    "description" TEXT
);
COMMENT ON TABLE "conversationtopic" IS 'Hierarchical topic extracted by AI from conversations.';
        CREATE TABLE IF NOT EXISTS "conversationclaim" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "claim_text" TEXT NOT NULL,
    "normalized_text" TEXT,
    "embedding" vector(1024),
    "claim_type" VARCHAR(128),
    "evidence_basis" TEXT,
    "sentiment" VARCHAR(32),
    "conversation_id" INT NOT NULL REFERENCES "conversation" ("id") ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS "idx_conversatio_claim_t_587b5f" ON "conversationclaim" ("claim_type");
CREATE INDEX IF NOT EXISTS "idx_conversatio_sentime_2ab77a" ON "conversationclaim" ("sentiment");
CREATE INDEX IF NOT EXISTS "idx_conversatio_convers_5a7baf" ON "conversationclaim" ("conversation_id");
COMMENT ON TABLE "conversationclaim" IS 'AI-extracted claim belonging to a conversation.';
        CREATE TABLE IF NOT EXISTS "conversationentityclaim" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "confidence" DOUBLE PRECISION,
    "claim_id" INT NOT NULL REFERENCES "conversationclaim" ("id") ON DELETE CASCADE,
    "entity_id" INT NOT NULL REFERENCES "conversationentity" ("id") ON DELETE CASCADE,
    CONSTRAINT "uid_conversatio_entity__0cd203" UNIQUE ("entity_id", "claim_id")
);
CREATE INDEX IF NOT EXISTS "idx_conversatio_claim_i_a77b54" ON "conversationentityclaim" ("claim_id");
CREATE INDEX IF NOT EXISTS "idx_conversatio_entity__e74f7c" ON "conversationentityclaim" ("entity_id");
COMMENT ON TABLE "conversationentityclaim" IS 'Association between a ConversationEntity and a ConversationClaim with confidence.';
        CREATE TABLE IF NOT EXISTS "conversationtopicclaim" (
    "id" SERIAL NOT NULL PRIMARY KEY,
    "confidence" DOUBLE PRECISION,
    "claim_id" INT NOT NULL REFERENCES "conversationclaim" ("id") ON DELETE CASCADE,
    "topic_id" INT NOT NULL REFERENCES "conversationtopic" ("id") ON DELETE CASCADE,
    CONSTRAINT "uid_conversatio_topic_i_217fea" UNIQUE ("topic_id", "claim_id")
);
CREATE INDEX IF NOT EXISTS "idx_conversatio_claim_i_1d98b2" ON "conversationtopicclaim" ("claim_id");
CREATE INDEX IF NOT EXISTS "idx_conversatio_topic_i_c1796b" ON "conversationtopicclaim" ("topic_id");
COMMENT ON TABLE "conversationtopicclaim" IS 'Association between a ConversationTopic and a ConversationClaim with confidence.';"""


async def downgrade(db: BaseDBAsyncClient) -> str:
    return """
        DROP TABLE IF EXISTS "conversationentityclaim";
        DROP TABLE IF EXISTS "conversationtopicclaim";
        DROP TABLE IF EXISTS "conversationtopic";
        DROP TABLE IF EXISTS "conversationentity";
        DROP TABLE IF EXISTS "conversationclaim";"""


MODELS_STATE = (
    "eJztXVlz27YW/iscPaUzacaR1/ZNdpTGt14yttLbaabDgUhY4pgkVBKKo/b6v18A3EAAFB"
    "dTMsnixWMB51DgB5wFHxb9M/KQDd3w3QXyMbDw6Gfjn5EPPEj+EaveGiOwWmUVtACDuctk"
    "LU5oHuIgetYDcENIimwYWoGzwg7ySam/dl1aiCwi6PiLrGjtO3+toYnRAuIlDEjF1z9Jse"
    "Pb8DsMk4+rR/PBga6da6xj0+9m5SberFjZpY8/MkH6bXPTQu7a8zPh1QYvkZ9KOz5r/gL6"
    "MAAY0sfjYE2bT1sXv2jyRlFLM5GoiZyODR/A2sXc687NrGxkmje3M/N+OjPNUQ2ACMwUXN"
    "LUkL39gjbhx/H7o9Ojs8OTozMiwpqZlpw+R1+dARMpMnhuZqNnVg8wiCQYxhmoD04QYpN9"
    "ksC9WIJAjW5eS0CZNF9EOcGUgzkGMUU5EclgzobWPnD2wHfThf4CL8nH4/fjLaj+Nrm7+D"
    "S5e0OkfqBfiYgtRDZyE1eNozoKfQa1CxognVPSQFcCekVAgqa/9uYwqIO1qKfhrgS3B8MQ"
    "LKBZyz/nlcr9dA+QbsFT09j38Kh01DFgMsQfUQCdhf8r3DCkL0mjgG+p/EUc7a+zJ/UL4e"
    "dkECWlWRMD8JRmDMLYIgCQ14Y4Mv7J/cXkw3TEkJ4D6/EJBLaZg5zWoDESSlJZucobe2IJ"
    "8Mn32/GL0GZnidY3GIQgfnNVIpbVl2VjeUmdkvXJ0LelZAFcuRszQAjXc6mSXitetfdQSz"
    "612PSzPrBc4HihDP55rPfx1zvopsan9rO8MV/Q51VAXxrpHXW5z7KXVA1gGcBbH84Q+bPz"
    "WPWq47ZqpJJMNhesSCuMmy9XV0K0KotAUs6gGMfXwN/MEP3bekd0y1lv6Qn2ZqYQgbn3DK"
    "iFQzuV4ENuBCkKWIc8wo2cdqTdFdfy2rEIXgZovVhKtVyqp0xeSLkpdcJz5cQj8kUl2Ufq"
    "sKqlIFYqXpaHjCaXP8LvTAbaBtMz5tBF/oJ0o4GRAQz+we9GQjc30dcZTrcyHNZrJibdKI"
    "M7I6VqdPNajSbnHQ2vKhRn099n9MleGP7ljrg5+Jvrye9seu5t4pqr25tfEnFuzn5xdXsu"
    "TNV9FHjAdf4mXq0u+grVIfAj++4B6M2hbdMWSdj/Bi2MCqipnJqAu+uEPaRLtgD/jQEhAB"
    "dbP31nCbliSi+vtaMBu1fXnOPz3o/PKvB5RKqQz2N1whD95tiQJIPmHISOIncs9hGypnYR"
    "9V1ECH3seNBXuOfigZ5TGtw4P6xCWx8Ws9aHEmmtSMcrJnkKzUZES4VcpG853xb6WuQrX8"
    "hhi0Rpv7CuSg8ohlpdNptz68RB4I3ZNrM1ZY8dHL/F+wqMVo7VOnAz+tTB4bav1ZNo2I1K"
    "WIxY6m1VGgNm8qU8xgXwke9YwDUiLSNjJeYbY3JpPATIy3ERoUxmNH2IgtH4OrKSh6UbBm"
    "KbZ6PwT015vCblIfVN5SmMpLkr6uP18rud7EvgB38NvAW1weXSO5kz8i2TsC6eMApqerZY"
    "bbbYaElT53/dzWMqLckISNfJaOosz4Qhshyma8whfoLQN4Aht8MAvi1UsKYZTw5e0ozlIe"
    "KCFAs4u/gGZUKUpXMRADoFetUUKO0xBQHgIlDMt3BqAswPVG9QQeLD7Zfzq6nx+W56cXl/"
    "eXuTCwtRJS0iBU5EAtxNJ1dKrrweq8WpaDorGcxS9KyFaU5Hg1rKEWbuukV2MKMA+oV1VY"
    "4wN8jU7KDkGlqGuMXkr4sI866xq5uJGZlYlkBGQpVTR5yKlyaNnxzS74G1ZEwW02vEhjV/"
    "jN7h061cry7J1S619brQ7p7Z0mxL59kWvWbUPa6FQ69KpKzJtLAeb5VoYa3YJc9S/wuUNE"
    "uaKGiW5fUjr2ZZNMvSs8EsRs1akPIqGtJSjiX11S3O/9N5Zb+Qrjr/50eYJlj+RQRLchZM"
    "kSxyx8SKs0PuHJc+nt0rB7otwfLCRe09JbzOIA4u5UmO8fFJBZKDSBWSHKxOIDkIGjLGH0"
    "gp3ehewHDEOgLGdqz0Lvmnt75USXRcXk/vZ5Przzm248NkNqU143xqG5e+EbsifYjx38vZ"
    "J4N+NP64vWFZ8AqFeBGwb8zkZn/QuDcCa4xMHz2ZwOaBTIqTIqlnTYLr96QrqpqRpDhAWz"
    "o5qmBKJ0eFlkSrhKVL26FY1DSlTKsFY+rPxLB3xhT1UyNzUqgOgRPetT3VPTmrj8s2PwtH"
    "sTPZErejusbiP/e3N8Wg5xRFL+ZY2PifMbizsxSR7b0gAi74JPoAfWy8a3agj403PDYe39"
    "FChh/dOVAnOsqaQxi4e1idzgOnZHOroq7mdTXwBRfMOo/QDCCwshuKqlE/suKumHQZ8oNd"
    "4d3y0oTthI3xVepqiEWIlxAEuBHACk0NrwjvCrlunRQ6kdeZc/PMuVt3efZ/ZVPGFiOz0Q"
    "XUBdr6JmoZ6HUIg3rgchoa0NI1eXEotrB6PPg7vgvMt3x9ftvltK8KcxdX5rffT6vEl5p+"
    "C8h+iR8zzNHL+cfmF/pY2Q/yvGh3cfKQYUCdp4+XZE5gm8X3INeBanA+VfKLSo5dQ5RAhN"
    "Z4gchTzCAGoh20eMGeLV1Xgs3xLeRp2Fo/CcHZLg3Q22/YSwBO7t+vd+5kQAYt7wFUX1LY"
    "xqX5L72lsFc354svK16fnwvC+ZvzFfccitfn59P8tm7Oz0ZEyR7Q1FyK94LyFlW6JzTghV"
    "vdG/p1FKJ1EI1KDAJS8bIDOefO4t+yZfSn8fjw8HR8cHhydnx0enp8dpBO9OWqbTP+88tf"
    "6KT/LU8Zlm8sDSEZhdixzNAisyXFHKr49I6sqk/wVDjBg6G3Ij3kNkBcVtWIV0GcnaVoAH"
    "deT2NdAesoDtQjbnM6+1tC6zh3mxvBLKbWPKPG62hUyxnxLIXZG0HbNYSrUok5iy2nZ+OU"
    "UCNb4dwfb7VdOpfGuHHFRCThzItnHwk5r4+j9cpTvt0ya8AOdmvt+k8V9K66atsZG2xifO"
    "HWxa55zB2h3OhiHb2Ws/9LdCYwcKylKuTENVuDDshkdNgZStihnKtyoaHYK3IqA/SK4+Pj"
    "Smegj7ecgT4WYw81qhoIx+IDRPf9wUEFdIlU8Y8W0DrpN8Cw8mfWivfEciov2hbbNbT3sS"
    "+2RrhvP5g9/x+aiBkF"
)
