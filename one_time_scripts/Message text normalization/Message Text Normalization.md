# Message Text Normalization

## هدف

برای استفاده از متن پیام‌ها در مراحل بعدی مانند **Semantic Similarity، Topic Detection، Embedding و Retrieval**، یک نسخه نرمال‌شده از متن ایجاد می‌شود، بدون اینکه متن اصلی Telegram تغییر کند.

در مدل `Message` دو فیلد مجزا داریم:

```python
text
normalized_text
```

`text` همیشه نسخه اصلی و دست‌نخورده باقی می‌ماند.

---

## Normalization Pipeline

برای هر پیام، عملیات زیر به ترتیب انجام می‌شود:

### 1. Unicode Normalization

از `NFKC` برای یکسان‌سازی representation کاراکترها استفاده می‌شود:

```python
unicodedata.normalize("NFKC", text)
```

این مرحله تفاوت‌های Unicode که از نظر معنایی یکسان هستند را کاهش می‌دهد.

---

### 2. Persian / Arabic Character Normalization

کاراکترهای رایج عربی که در متن فارسی استفاده می‌شوند به معادل فارسی تبدیل می‌شوند:

```text
ي → ی
ى → ی
ك → ک
```

هدف این مرحله جلوگیری از ایجاد تفاوت مصنوعی بین متن‌هایی مانند:

```text
علي
علی
```

---

### 3. Invisible / Control Character Cleanup

کاراکترهای کنترل و برخی کاراکترهای نامرئی حذف می‌شوند.

اما دو کاراکتر مهم حفظ می‌شوند:

```text
ZWNJ → \u200c
ZWJ  → \u200d
```

`ZWNJ` برای متن فارسی و `ZWJ` برای ساختار بعضی emojiها اهمیت دارند.

بنابراین sequenceهایی مانند:

```text
👨‍💻
👨‍👩‍👧‍👦
```

نباید با حذف `ZWJ` خراب شوند.

---

### 4. Whitespace Normalization

فاصله‌های متوالی و whitespaceهای مختلف به یک فاصله معمولی تبدیل شده و whitespace ابتدا و انتهای متن حذف می‌شود.

مثلاً:

```text
"   استاد    خیلی   خوبه   "
```

تبدیل می‌شود به:

```text
"استاد خیلی خوبه"
```

---

### 5. URL Normalization

URLها به placeholder تبدیل می‌شوند:

```text
https://example.com/test
```

→

```text
<URL>
```

هدف این است که URLهای متفاوت باعث ایجاد تفاوت غیرضروری در embedding و similarity نشوند.

---

### 6. Mention Normalization

Telegram mentionها به یک placeholder مشترک تبدیل می‌شوند:

```text
@ali
@mohammad
@some_user
```

→

```text
<USER>
```

این کار باعث می‌شود username مشخص، بخش اصلی semantic content پیام محسوب نشود.

---

## مواردی که عمداً Normalize نمی‌شوند

### Emoji

Emoji حذف یا تبدیل نمی‌شوند:

```text
😂😂😂
❤️
👍🏽
```

همان‌طور باقی می‌مانند.

پیام‌هایی که کاملاً از emoji تشکیل شده‌اند نیز حذف نمی‌شوند؛ چون می‌توانند در تشخیص sentiment و context مفید باشند.

---

### Repeated Characters

تکرار حروف حفظ می‌شود:

```text
عااااالیییی
```

به:

```text
عالی
```

تبدیل نمی‌شود.

چون شدت احساس یا لحن ممکن است از همین تکرار مشخص شود.

---

## اصل طراحی

Normalization باید **Noise Reduction** انجام دهد، نه اینکه محتوای پیام را تغییر دهد.

بنابراین:

```text
Raw Telegram Message
        │
        ▼
   Normalization
        │
        ▼
normalized_text
```

در تمام مراحل بعدی NLP از `normalized_text` استفاده می‌شود، در حالی که `text` به عنوان **source of truth** حفظ می‌شود.

این تفکیک امکان بازگشت به متن اصلی و بررسی evidence واقعی پیام را نیز حفظ می‌کند.