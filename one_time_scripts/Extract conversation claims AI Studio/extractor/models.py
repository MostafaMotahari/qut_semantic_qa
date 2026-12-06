"""
These models extracted from the Telegram chat export file.
"Stands for" keywords are the reference name from export file.
"""

from tortoise import fields
from tortoise.models import Model


class VectorField(fields.Field):
    SQL_TYPE = "vector"

    def __init__(self, dimensions: int, **kwargs):
        self.dimensions = dimensions
        super().__init__(**kwargs)

    @property
    def field_type(self):
        return list[float]

    def get_for_dialect(self, dialect, key):
        if dialect == "postgres":
            return f"vector({self.dimensions})"
        return super().get_for_dialect(dialect, key)


class User(Model):
    id = fields.IntField(primary_key=True)
    title = fields.CharField(max_length=512, null=True) # Stands for from
    from_id = fields.CharField(max_length=512) # Stands for from_id

    class Meta:
        app = "models"


class Message(Model):
    id = fields.IntField(primary_key=True)
    msg_type = fields.CharField(max_length=256) # Stands for type
    date = fields.DatetimeField(index=True)
    date_unixtime = fields.CharField(max_length=64)
    reply_to_message = fields.ForeignKey("models.Message", related_name="replies", null=True)
    reply_root = fields.ForeignKey("models.Message", related_name="thread_messages", null=True, index=True)
    edited = fields.DatetimeField(null=True)
    edited_unixtime = fields.CharField(max_length=64, null=True)
    text = fields.TextField(null=True)
    text_entities = fields.JSONField(null=True)
    normalized_text = fields.TextField(null=True)
    embedding = VectorField(dimensions=1024, null=True)

    forwarded_from = fields.CharField(max_length=512, null=True) 
    forwarded_from_id = fields.CharField(max_length=512, null=True)

    like_reactions = fields.IntegerField(default=0)
    dislike_reactions = fields.IntegerField(default=0)
    heart_reactions = fields.IntegerField(default=0)

    poll = fields.JSONField(null=True)

    user = fields.ForeignKey("models.User", related_name="messages", null=True)

    class Meta:
        app = "models"


class Contact(Model):
    id = fields.IntField(primary_key=True)
    first_name = fields.CharField(max_length=512, null=True)
    last_name = fields.CharField(max_length=512, null=True)
    phone_number = fields.CharField(max_length=512, null=True)

    message = fields.ForeignKey("models.Message", related_name="contact", null=True)

    class Meta:
        app = "models"


class MessageRelation(Model):
    id = fields.BigIntField(primary_key=True)

    source = fields.ForeignKey(
        "models.Message",
        related_name="outgoing_relations",
        on_delete=fields.CASCADE,
    )

    target = fields.ForeignKey(
        "models.Message",
        related_name="incoming_relations",
        on_delete=fields.CASCADE,
    )

    semantic_score = fields.FloatField(null=True)
    temporal_score = fields.FloatField(null=True)
    topic_score = fields.FloatField(null=True)

    class Meta:
        app = "models"
        unique_together = (("source", "target"),)


class Conversation(Model):
    id = fields.IntField(primary_key=True)
    reply_root = fields.OneToOneField(
        "models.Message",
        related_name="root_conversation",
        null=True,
        on_delete=fields.SET_NULL,
    )
    messages = fields.ManyToManyField(
        "models.Message",
        related_name="conversations",
        through="conversation_message",
        forward_key="message_id",
        backward_key="conversation_id",
    )

    class Meta:
        app = "models"


class ConversationClaim(Model):
    """AI-extracted claim belonging to a conversation."""

    id = fields.IntField(primary_key=True)
    conversation = fields.ForeignKey(
        "models.Conversation",
        related_name="claims",
        on_delete=fields.CASCADE,
        index=True,
    )
    claim_text = fields.TextField()
    embedding = VectorField(dimensions=1024, null=True)
    claim_type = fields.CharField(max_length=128, null=True, index=True)
    evidence_basis = fields.TextField(null=True)
    sentiment = fields.CharField(max_length=32, null=True, index=True)
    source_messages = fields.ManyToManyField(
        "models.Message",
        related_name="source_claims",
        through="conversation_claim_source_message",
        forward_key="message_id",
        backward_key="claim_id",
    )

    class Meta:
        app = "models"


class ConversationEntity(Model):
    """Canonical entity extracted by AI from conversations."""

    id = fields.IntField(primary_key=True)
    canonical_name = fields.CharField(max_length=512, index=True)
    entity_type = fields.CharField(max_length=128, null=True, index=True)
    description = fields.TextField(null=True)

    class Meta:
        app = "models"
        unique_together = (("canonical_name", "entity_type"),)


class ConversationEntityClaim(Model):
    """Association between a ConversationEntity and a ConversationClaim with confidence."""

    id = fields.IntField(primary_key=True)
    entity = fields.ForeignKey(
        "models.ConversationEntity",
        related_name="entity_claims",
        on_delete=fields.CASCADE,
        index=True,
    )
    claim = fields.ForeignKey(
        "models.ConversationClaim",
        related_name="entity_claims",
        on_delete=fields.CASCADE,
        index=True,
    )
    confidence = fields.FloatField(null=True)

    class Meta:
        app = "models"
        unique_together = (("entity", "claim"),)


class ConversationTopic(Model):
    """Hierarchical topic extracted by AI from conversations."""

    id = fields.IntField(primary_key=True)
    name = fields.CharField(max_length=512, unique=True)
    description = fields.TextField(null=True)
    parent = fields.ForeignKey(
        "models.ConversationTopic",
        related_name="children",
        null=True,
        on_delete=fields.SET_NULL,
        index=True,
    )

    class Meta:
        app = "models"


class ConversationTopicClaim(Model):
    """Association between a ConversationTopic and a ConversationClaim with confidence."""

    id = fields.IntField(primary_key=True)
    topic = fields.ForeignKey(
        "models.ConversationTopic",
        related_name="topic_claims",
        on_delete=fields.CASCADE,
        index=True,
    )
    claim = fields.ForeignKey(
        "models.ConversationClaim",
        related_name="topic_claims",
        on_delete=fields.CASCADE,
        index=True,
    )
    confidence = fields.FloatField(null=True)

    class Meta:
        app = "models"
        unique_together = (("topic", "claim"),)


class MessageRepository:
    @staticmethod
    def _to_vector(embedding: list[float]) -> str:
        return "[" + ",".join(map(str, embedding)) + "]"

    @classmethod
    async def search_messages(
        cls,
        conn,
        embedding: list[float],
        limit: int = 10,
    ) -> list[dict]:
        """
        Find the most semantically similar messages using pgvector/HNSW.
        Results are ordered by cosine similarity descending.
        """
        vector = cls._to_vector(embedding)

        return await conn.execute_query_dict(
            """
            SELECT
                id,
                text,
                normalized_text,
                date,
                reply_to_message_id,
                1 - (embedding <=> $1::vector) AS similarity
            FROM message
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> $1::vector
            LIMIT $2
            """,
            [vector, limit],
        )

    @classmethod
    async def cosine_similarity(
        cls,
        conn,
        embedding_a: list[float],
        embedding_b: list[float],
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.
        """
        vector_a = cls._to_vector(embedding_a)
        vector_b = cls._to_vector(embedding_b)

        result = await conn.execute_query_dict(
            """
            SELECT 1 - ($1::vector <=> $2::vector) AS similarity
            """,
            [vector_a, vector_b],
        )

        return float(result[0]["similarity"])

    @classmethod
    async def bulk_update_embeddings(
        cls,
        conn,
        embeddings: list[tuple[int, list[float]]],
        batch_size: int = 1000,
    ) -> None:
        """
        Update Message.embedding for existing messages.

        embeddings:
            [(message_id, embedding), ...]
        """

        for start in range(0, len(embeddings), batch_size):
            batch = embeddings[start:start + batch_size]

            values = []
            params = []

            for message_id, embedding in batch:
                values.append(f"(${len(params) + 1}, ${len(params) + 2}::vector)")
                params.extend([
                    message_id,
                    cls._to_vector(embedding),
                ])

            query = f"""
                UPDATE message AS m
                SET embedding = v.embedding
                FROM (
                    VALUES {", ".join(values)}
                ) AS v(id, embedding)
                WHERE m.id = v.id
            """

            await conn.execute_query(query, params)

    @classmethod
    async def bulk_update_reply_roots(
        cls,
        conn,
        roots: list[tuple[int, int]],
        batch_size: int = 5000,
    ) -> None:
        """
        Update Message.reply_root_id for existing messages in batches.

        roots:
            [(message_id, reply_root_id), ...]
        """
        for start in range(0, len(roots), batch_size):
            batch = roots[start:start + batch_size]

            values = []
            params = []

            for message_id, root_id in batch:
                values.append(f"(${len(params) + 1}::int, ${len(params) + 2}::int)")
                params.extend([message_id, root_id])

            query = f"""
                UPDATE message AS m
                SET reply_root_id = v.reply_root_id
                FROM (
                    VALUES {", ".join(values)}
                ) AS v(id, reply_root_id)
                WHERE m.id = v.id
            """

            await conn.execute_query(query, params)

    @classmethod
    async def get_conversation_thread(
        cls,
        conn,
        root_id: int,
    ) -> list[dict]:
        """
        Fetch all messages belonging to a conversation thread ordered by date.
        """
        return await conn.execute_query_dict(
            """
            SELECT
                m.id,
                m.date,
                m.text,
                m.normalized_text,
                m.reply_to_message_id,
                m.reply_root_id,
                u.title AS sender_name
            FROM message AS m
            LEFT JOIN "user" AS u ON u.id = m.user_id
            WHERE m.reply_root_id = $1
            ORDER BY m.date ASC, m.id ASC
            """,
            [root_id],
        )
