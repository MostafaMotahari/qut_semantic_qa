# محاسبه Semantic Similarity بین پیام‌های مرتبط

## هدف

در این مرحله، برای تمام روابط موجود در `MessageRelation`، میزان شباهت معنایی (`semantic_score`) بین پیام مبدأ و مقصد محاسبه و در دیتابیس ذخیره می‌شود.

روابط در این مرحله از قبل توسط مرحله‌ی Temporal Window ایجاد شده‌اند؛ بنابراین هیچ رابطه‌ی جدیدی ساخته نمی‌شود.

---

## ورودی

هر رکورد `MessageRelation` شامل دو پیام است:

```text
source → target
```

و embedding هر دو پیام قبلاً در فیلد `Message.embedding` ذخیره شده است.

ساختار مورد استفاده:

```text
MessageRelation
├── source
├── target
├── temporal_score
├── semantic_score
└── topic_score
```

در این مرحله فقط `semantic_score` محاسبه می‌شود.

---

## روش محاسبه

محاسبه مستقیماً در PostgreSQL و با استفاده از `pgvector` انجام می‌شود و embeddingها به Python منتقل نمی‌شوند.

برای هر رابطه:

```sql
1 - (source.embedding <=> target.embedding)
```

محاسبه می‌شود.

در `pgvector` عملگر:

```text
<=>
```

فاصله‌ی Cosine را برمی‌گرداند. بنابراین:

```text
Cosine Similarity = 1 - Cosine Distance
```

نتیجه در فیلد زیر ذخیره می‌شود:

```text
MessageRelation.semantic_score
```

---

## پردازش Batch

به دلیل احتمال زیاد بودن تعداد روابط، رکوردها به صورت batch پردازش می‌شوند.

Batch پیش‌فرض:

```text
5000 relations
```

در هر مرحله فقط روابطی انتخاب می‌شوند که:

```sql
semantic_score IS NULL
```

و هر دو پیام embedding معتبر داشته باشند:

```sql
source.embedding IS NOT NULL
target.embedding IS NOT NULL
```

بنابراین اجرای مجدد اسکریپت، روابطی که قبلاً پردازش شده‌اند را دوباره محاسبه نمی‌کند.

---

## Query اصلی

منطق اصلی پردازش به شکل زیر است:

```sql
WITH batch AS (
    SELECT
        r.id,
        s.embedding AS source_embedding,
        t.embedding AS target_embedding
    FROM message_relation AS r
    JOIN message AS s
        ON s.id = r.source_id
    JOIN message AS t
        ON t.id = r.target_id
    WHERE r.semantic_score IS NULL
      AND s.embedding IS NOT NULL
      AND t.embedding IS NOT NULL
    ORDER BY r.id
    LIMIT 5000
)
UPDATE message_relation AS r
SET semantic_score =
    1 - (batch.source_embedding <=> batch.target_embedding)
FROM batch
WHERE r.id = batch.id;
```

---

## استفاده از HNSW

در این مرحله از HNSW استفاده نمی‌شود.

HNSW برای جستجوی nearest neighbors مناسب است؛ اما در اینجا زوج پیام‌ها از قبل در `MessageRelation` مشخص شده‌اند و فقط باید similarity همان زوج‌ها محاسبه شود.

بنابراین محاسبه مستقیم `<=>` در PostgreSQL کافی است.

---

## نتیجه

پس از تکمیل این مرحله، ساختار روابط به شکل زیر خواهد بود:

```text
MessageRelation
├── source
├── target
├── temporal_score    ← Temporal Window
├── semantic_score    ← این مرحله
└── topic_score       ← مرحله بعد
```

در نتیجه، هر رابطه‌ی موجود اکنون علاوه بر نزدیکی زمانی، دارای یک معیار شباهت معنایی بین دو پیام نیز خواهد بود.