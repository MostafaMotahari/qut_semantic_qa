# Message Embedding Pipeline

## Overview

Pipeline تولید و ذخیره‌سازی embedding برای پیام‌های Telegram:

```text
PostgreSQL
    │
    │ Export normalized_text
    ▼
messages_for_embedding.csv
    │
    │ Google Colab
    ▼
Diba-Embed
    │
    │ 1024-dimensional float32
    ▼
embeddings.dat + message_ids.npy
    │
    │ Import
    ▼
PostgreSQL
    │
    ▼
message.embedding
    │
    ▼
HNSW Index
```

---

## 1. Embedding Model

**Model:** `Dibachain/Diba-Embed`

**Hugging Face:** https://huggingface.co/Dibachain/Diba-Embed

| Property | Value |
|---|---|
| Model | `Dibachain/Diba-Embed` |
| Parameters | ~0.6B |
| Embedding dimension | `1024` |
| Data type | `float32` |
| Vector size | `1024 × 4 = 4096 bytes` |
| Similarity | Cosine similarity |
| Runtime | Google Colab GPU |
| Library | `sentence-transformers` |

Embeddingها با `normalize_embeddings=True` تولید شدند.

---

# 2. Export Messages

فقط `normalized_text` برای embedding استفاده می‌شود.

پیام‌هایی که `normalized_text` آن‌ها `NULL` یا خالی است export نمی‌شوند.

```python
import asyncio
import csv

from tortoise import Tortoise

from src.models import Message
from database import TORTOISE_ORM


OUTPUT_FILE = "messages_for_embedding.csv"


async def main():
    await Tortoise.init(TORTOISE_ORM)

    try:
        with open(
            OUTPUT_FILE,
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as f:
            writer = csv.writer(f)

            writer.writerow([
                "id",
                "text",
            ])

            count = 0

            async for message in (
                Message
                .filter(
                    normalized_text__isnull=False
                )
                .exclude(
                    normalized_text=""
                )
                .only(
                    "id",
                    "normalized_text"
                )
                .order_by("id")
            ):
                writer.writerow([
                    message.id,
                    message.normalized_text,
                ])

                count += 1

        print(
            f"Exported: {count:,} messages"
        )

    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
```

### Output

```text
messages_for_embedding.csv
```

ساختار:

```csv
id,text
1,متن نرمال شده پیام اول
2,متن نرمال شده پیام دوم
3,متن نرمال شده پیام سوم
```

تعداد پیام‌های export شده در این پروژه:

```text
111,025
```

---

# 3. Google Colab Setup

فایل `messages_for_embedding.csv` به Google Colab منتقل می‌شود.

نصب dependencyها:

```python
!pip install -q -U sentence-transformers pandas numpy tqdm
```

بررسی GPU:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )
else:
    raise RuntimeError(
        "GPU is not available."
    )
```

---

# 4. Load Diba-Embed

```python
from sentence_transformers import SentenceTransformer


MODEL_NAME = "Dibachain/Diba-Embed"


model = SentenceTransformer(
    MODEL_NAME,
    trust_remote_code=True,
    device="cuda",
)

print(
    "Device:",
    model.device
)
```

---

# 5. Embedding Configuration

```python
GPU_BATCH_SIZE = 4
CHUNK_SIZE = 1000
EMBEDDING_DIM = 1024
```

### `GPU_BATCH_SIZE`

تعداد متن‌هایی که همزمان روی GPU پردازش می‌شوند.

به دلیل محدودیت VRAM مقدار `4` استفاده شد.

### `CHUNK_SIZE`

تعداد پیام‌هایی که در هر مرحله از disk خوانده و پردازش می‌شوند.

---

# 6. Generate Embeddings

برای جلوگیری از نگه‌داشتن تمام embeddingها در RAM از `numpy.memmap` استفاده می‌شود.

```python
import gc

import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer


MODEL_NAME = "Dibachain/Diba-Embed"

GPU_BATCH_SIZE = 4
CHUNK_SIZE = 1000
EMBEDDING_DIM = 1024

EMBEDDINGS_FILE = "embeddings.dat"
IDS_FILE = "message_ids.npy"


df = pd.read_csv(
    "messages_for_embedding.csv",
    usecols=["id", "text"],
)

df["text"] = (
    df["text"]
    .fillna("")
    .astype(str)
)

df = df[
    df["text"].str.strip() != ""
].reset_index(drop=True)


ids = df["id"].to_numpy(
    dtype=np.int64
)

N = len(df)

print(
    f"Messages: {N:,}"
)


model = SentenceTransformer(
    MODEL_NAME,
    trust_remote_code=True,
    device="cuda",
)


embeddings = np.memmap(
    EMBEDDINGS_FILE,
    dtype="float32",
    mode="w+",
    shape=(
        N,
        EMBEDDING_DIM,
    ),
)


for start in tqdm(
    range(0, N, CHUNK_SIZE),
    desc="Embedding",
):
    end = min(
        start + CHUNK_SIZE,
        N,
    )

    chunk_texts = (
        df.iloc[start:end]
        ["text"]
        .tolist()
    )

    chunk_embeddings = model.encode(
        chunk_texts,
        batch_size=GPU_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    embeddings[start:end] = (
        chunk_embeddings
    )

    embeddings.flush()

    del chunk_embeddings
    del chunk_texts

    gc.collect()
    torch.cuda.empty_cache()


np.save(
    IDS_FILE,
    ids,
)

embeddings.flush()

print("Done.")
```

---

# 7. Colab Output

دو فایل خروجی:

```text
embeddings.dat
message_ids.npy
```

## embeddings.dat

Shape:

```text
(N, 1024)
```

برای 111,025 پیام:

```text
111,025 × 1,024 × 4
≈ 454 MB
```

هر embedding:

```text
1024 × float32
= 4096 bytes
```

## message_ids.npy

Mapping بین embedding و Message:

```text
message_ids[0] → Message ID
embeddings[0]  → همان Message
```

مثال:

```text
message_ids[0] = 24
embeddings[0]  = embedding مربوط به Message 24
```

---

# 8. PostgreSQL + pgvector

فعال‌سازی extension:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

بررسی:

```sql
SELECT
    extname,
    extversion
FROM pg_extension
WHERE extname = 'vector';
```

---

# 9. Vector Field

در Tortoise یک `VectorField` سفارشی استفاده شده است:

```python
class VectorField(fields.Field):
    SQL_TYPE = "vector"

    def __init__(
        self,
        dimensions: int,
        **kwargs
    ):
        self.dimensions = dimensions
        super().__init__(**kwargs)

    @property
    def field_type(self):
        return list[float]

    def get_for_dialect(
        self,
        dialect,
        key
    ):
        if dialect == "postgres":
            return (
                f"vector({self.dimensions})"
            )

        return super().get_for_dialect(
            dialect,
            key
        )
```

در `Message`:

```python
embedding = VectorField(
    dimensions=1024,
    null=True,
)
```

نوع ستون PostgreSQL:

```sql
embedding vector(1024)
```

---

# 10. Import Embeddings

فایل‌های زیر از Colab به سرور منتقل می‌شوند:

```text
embeddings.dat
message_ids.npy
```

Import به صورت batch انجام می‌شود.

```python
import asyncio

import numpy as np

from tortoise import Tortoise
from tortoise.transactions import in_transaction

from database import TORTOISE_ORM


EMBEDDINGS_FILE = "embeddings.dat"
IDS_FILE = "message_ids.npy"

EMBEDDING_DIM = 1024
BATCH_SIZE = 1000


def vector_to_pgvector(
    vector: np.ndarray,
) -> str:
    return (
        "["
        + ",".join(map(str, vector))
        + "]"
    )


async def import_embeddings():

    message_ids = np.load(
        IDS_FILE
    )

    embeddings = np.memmap(
        EMBEDDINGS_FILE,
        dtype=np.float32,
        mode="r",
        shape=(
            len(message_ids),
            EMBEDDING_DIM,
        ),
    )

    print(
        f"Embeddings: "
        f"{len(embeddings):,}"
    )

    print(
        f"IDs: "
        f"{len(message_ids):,}"
    )

    if len(message_ids) != len(
        embeddings
    ):
        raise ValueError(
            "IDs count does not match "
            "embeddings count"
        )

    total_updated = 0

    for start in range(
        0,
        len(message_ids),
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            len(message_ids),
        )

        batch_ids = (
            message_ids[start:end]
        )

        batch_embeddings = (
            embeddings[start:end]
        )

        values = []
        params = []

        for (
            message_id,
            embedding,
        ) in zip(
            batch_ids,
            batch_embeddings,
        ):

            param_id = (
                len(params) + 1
            )

            param_vector = (
                param_id + 1
            )

            values.append(
                f"(${param_id}::integer, "
                f"${param_vector}::vector)"
            )

            params.append(
                int(message_id)
            )

            params.append(
                vector_to_pgvector(
                    embedding
                )
            )

        query = f"""
            UPDATE message AS m
            SET embedding = v.embedding
            FROM (
                VALUES
                    {", ".join(values)}
            ) AS v(id, embedding)
            WHERE m.id = v.id
        """

        async with in_transaction() as conn:
            await conn.execute_query(
                query,
                params,
            )

        total_updated += len(
            batch_ids
        )

        print(
            f"Imported: "
            f"{total_updated:,}/"
            f"{len(message_ids):,}"
        )

    print("Done.")


async def main():

    await Tortoise.init(
        TORTOISE_ORM
    )

    try:
        await import_embeddings()

    finally:
        await Tortoise.close_connections()


if __name__ == "__main__":
    asyncio.run(main())
```

`::integer` برای جلوگیری از خطای:

```text
operator does not exist:
integer = text
```

استفاده می‌شود.

---

# 11. Verify Import

تعداد embeddingهای ذخیره‌شده:

```sql
SELECT
    COUNT(*) AS total_messages,
    COUNT(embedding) AS messages_with_embedding
FROM message;
```

بررسی dimension:

```sql
SELECT
    id,
    vector_dims(embedding) AS dimensions
FROM message
WHERE embedding IS NOT NULL
LIMIT 10;
```

خروجی مورد انتظار:

```text
dimensions
----------
1024
```

---

# 12. HNSW Index

برای semantic similarity search:

```sql
CREATE INDEX messages_embedding_hnsw_idx
ON messages
USING hnsw (
    embedding vector_cosine_ops
);
```

`vector_cosine_ops` برای cosine distance استفاده می‌شود.

---

# 13. Vector Similarity Search

```sql
SELECT
    id,
    1 - (
        embedding <=> $1::vector
    ) AS similarity
FROM messages
WHERE embedding IS NOT NULL
ORDER BY embedding <=> $1::vector
LIMIT 10;
```

در pgvector:

```text
embedding <=> query_vector
```

برابر cosine distance است.

بنابراین:

```text
cosine similarity
=
1 - cosine distance
```

---

# 14. Final Structure

```text
Message
│
├── text
├── normalized_text
│
└── embedding
       │
       ├── type: vector
       ├── dimensions: 1024
       └── dtype: float32
```

PostgreSQL:

```text
message.embedding
        │
        ▼
HNSW
messages_embedding_hnsw_idx
        │
        ▼
Cosine similarity search
```

---

# 15. Complete Pipeline

```text
Telegram messages
       │
       ▼
normalized_text
       │
       ▼
messages_for_embedding.csv
       │
       ▼
Google Colab
       │
       ├── Diba-Embed
       │
       ├── 1024 dimensions
       │
       └── float32
       │
       ▼
embeddings.dat
message_ids.npy
       │
       ▼
PostgreSQL + pgvector
       │
       └── embedding vector(1024)
               │
               ▼
        HNSW / cosine similarity
```