# ساخت و گسترش گفتگوها (Build Conversations)

## ۱. هدف

در پیام‌های تلگرام، ساختار گفتگوها در دو سطح شکل می‌گیرد:

1. **روابط قطعی (Definite Reply Chains):** پیام‌هایی که از طریق قابلیت Reply به یکدیگر متصل هستند و ریشه‌ی مشترک (`reply_root_id`) دارند.
2. **روابط استنتاجی (Inferred Relations):** پیام‌هایی که Reply مستقیم به یک گفتگو ندارند (مانند پیام‌های مستقل یا پیام‌های نزدیک از نظر زمانی)، اما در جدول `MessageRelation` دارای امتیازهای نزدیکی زمانی (`temporal_score`)، شباهت معنایی (`semantic_score`) و ارتباط موضوعی (`topic_score`) هستند.

هدف این بخش، ایجاد مدل [`Conversation`](file:///home/mousiol/Projects/qut_semantic_qa/client/backend/src/models.py#L101-L118) در پایگاه داده و پیاده‌سازی دو اسکریپت پیاپی برای ساخت اولیه گفتگوها از روی `reply_root_id` و سپس گسترش آن‌ها با استفاده از فرمول امتیازدهی روابط است.

---

## ۲. مدل پایگاه داده و مایگریشن (Aerich)

### ۲.۱. مدل `Conversation` در `client/backend/src/models.py`

مدل جدید `Conversation` به صورت رابطه‌ی **چند-به-چند (Many-to-Many)** با مدل `Message` پیاده‌سازی شده است تا هر گفتگو مجموعه پیام‌های خود را نگه دارد و در عین حال یک پیام بتواند در صورت عبور از آستانه، به بیش از یک گفتگو نیز اضافه شود:

```python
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
```

#### نکات کلیدی طراحی مدل
- **جدول `conversation`:** شامل `id` (کلید اصلی) و `reply_root_id` (ارجاع یکتا و اختیاری به `message.id` با رفتار `ON DELETE SET NULL`). یکتا بودن `reply_root_id` باعث می‌شود برای هر رشته‌ی ریپلای دقیقاً یک رکورد گفتگو ساخته شود و اجرای مجدد اسکریپت تکرار ایجاد نکند؛ در عین حال مقدار `NULL` برای گفتگوهای غیرریشه‌ای در آینده آزاد است.
- **جدول واسط `conversation_message`:** شامل `conversation_id` و `message_id` با محدودیت یکتای ترکیبی `UNIQUE ("conversation_id", "message_id")` و ایندکس روی `message_id`.

### ۲.۲. مایگریشن Aerich

فایل مایگریشن در مسیر زیر قرار دارد:

- [`5_20261125003300_update.py`](file:///home/mousiol/Projects/qut_semantic_qa/client/backend/migrations/models/5_20261125003300_update.py)

این فایل جداول `"conversation"` و `"conversation_message"` و ایندکس `"idx_conversation_message_message_id"` را همراه با `downgrade()` و `MODELS_STATE` به‌روز‌شده تولید می‌کند.

برای اعمال مایگریشن روی پایگاه داده (از پوشه `client/backend`):

```bash
aerich upgrade
```

---

## ۳. مرحله اول: ساخت گفتگوهای اولیه (Reply-Root + مستقل)

**اسکریپت:** [`populate_reply_root_conversations.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Build%20conversations/populate_reply_root_conversations.py)

### ۳.۱. شرح عملکرد
این اسکریپت در **دو فاز** گفتگوهای اولیه را ایجاد می‌کند:

#### فاز ۱ — گفتگوهای زنجیره‌ای Reply
1. تمامی پیام‌هایی که `reply_root_id IS NOT NULL` دارند را (به ترتیب `reply_root_id`، `date` و `id`) از جدول `message` می‌خواند.
2. پیام‌های دارای `reply_root_id` یکسان را در یک گروه قرار می‌دهد.
3. برای هر `reply_root_id` یکتا، یک رکورد مجزا در جدول `conversation` ایجاد می‌کند (با `ON CONFLICT (reply_root_id) DO NOTHING`).
4. تمام پیام‌های هر گروه را در جدول `conversation_message` به گفتگوی متناظر متصل می‌کند (با `ON CONFLICT (conversation_id, message_id) DO NOTHING`).

#### فاز ۲ — گفتگوهای تک‌پیامی مستقل
5. برای هر پیام مستقل (`reply_root_id IS NULL`) یک `Conversation` جداگانه با `reply_root_id = NULL` ایجاد می‌کند و آن پیام را به عنوان تنها عضو گفتگو در جدول `conversation_message` ثبت می‌کند.

> **دلیل ایجاد گفتگوی تک‌پیامی:** از آن‌جا که هدف نهایی استخراج ادعاها (Claim Extraction) از تمامی گفتگوهاست، اگر پیام‌های مستقل در هیچ گفتگویی قرار نگیرند، به‌طور کامل از خط پردازشی استخراج ادعا نادیده گرفته می‌شوند. با ایجاد یک گفتگوی تک‌پیامی برای هر پیام مستقل، اطمینان حاصل می‌شود که تمامی ۱۱۴,۱۲۷ پیام به حداقل یک گفتگو تعلق دارند.

### ۳.۲. پارامترها و نحوه اجرا

| پارامتر | پیش‌فرض | توضیح |
|---|---|---|
| `--dry-run` | غیرفعال | اجرای آزمایشی فقط‌خواندنی برای مشاهده آمار و نمونه‌ها بدون تغییر دیتابیس |
| `--batch-size` | `5000` | اندازه بسته برای درج دسته‌ای (`unnest`) در PostgreSQL |
| `--show-samples` | `3` | تعداد نمونه از بزرگ‌ترین گفتگوها جهت نمایش در خروجی |
| `--db-url` | مقدار `DATABASE_URL` یا `TORTOISE_ORM` | آدرس اختیاری اتصال به PostgreSQL |

نمونه اجرا:

```bash
# پیش‌نمایش بدون تغییر در پایگاه داده:
python "one_time_scripts/Build conversations/populate_reply_root_conversations.py" --dry-run

# اجرای نهایی و ثبت در پایگاه داده:
python "one_time_scripts/Build conversations/populate_reply_root_conversations.py"
```

---

## ۴. مرحله دوم: گسترش گفتگوها بر اساس امتیاز روابط (`MessageRelation`)

**اسکریپت:** [`expand_conversations_by_relations.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Build%20conversations/expand_conversations_by_relations.py)

### ۴.۱. ورودی‌های اسکریپت
این اسکریپت **۴ مقدار** را (به صورت ترتیبی یا با فلگ‌های نام‌دار) دریافت می‌کند:
1. **`temporal_weight`** (`-t` / `--temporal-weight`): وزن (پدل) امتیاز نزدیکی زمانی `temporal_score` ($\tau$) — مقدار نمونه: `0.15`
2. **`semantic_weight`** (`-s` / `--semantic-weight`): وزن (پدل) امتیاز شباهت معنایی `semantic_score` ($S$) — مقدار نمونه: `0.45`
3. **`topic_weight`** (`-p` / `--topic-weight`): وزن (پدل) امتیاز موضوعی نرمال‌شده `topic_score` ($T$) — مقدار نمونه: `0.40`
4. **`threshold`** (`-r` / `--threshold`): حد آستانه پذیرش رابطه ($R \ge \text{threshold}$)

### ۴.۲. نرمال‌سازی `topic_score` و فرمول محاسبه
از آن‌جا که امتیاز `topic_score` در جدول `messagerelation` در بازه `0` تا `5` ذخیره شده است، قبل از اعمال فرمول به بازه `[0, 1]` نرمال‌سازی می‌شود (بدون تغییر دادن مقدار اصلی در جدول `messagerelation`):

$$T_{\text{norm}} = \operatorname{clamp}\left(\frac{\text{topic\_score}}{5.0},\; 0.0,\; 1.0\right)$$

سپس امتیاز ترکیبی رابطه از فرمول زیر محاسبه می‌شود (با وزن‌های نمونه $0.45$، $0.40$ و $0.15$):

$$R = w_S \cdot S + w_T \cdot T_{\text{norm}} + w_\tau \cdot \tau$$

> **نکته درباره مقادیر `NULL`:** اگر هر یک از امتیازهای دارای وزن غیرصفر در رکورد `messagerelation` مقدار `NULL` داشته باشد (مثلاً پیام‌های خالی یا بدون متن که فاقد `embedding` و `semantic_score` هستند)، آن رابطه رد شده و در آمار به عنوان `Skipped (missing required score)` شمارش می‌شود.

### ۴.۳. الگوریتم پردازش گفتگوها
1. **بارگذاری گفتگوهای موجود:** فهرست تمام گفتگوها و پیام‌های فعلی آن‌ها از جدول‌های `conversation` و `conversation_message` خوانده می‌شود.
2. **خواندن روابط در دو جهت:** از آن‌جا که در مرحله `Temporal window` همیشه پیام قدیمی‌تر `source_id` و پیام جدیدتر `target_id` است، روابط به صورت دوطرفه (`source_id == msg_id` یا `target_id == msg_id`) ایندکس می‌شوند تا هم پیام‌های پیش از یک ترد و هم پیام‌های پس از آن بررسی شوند.
3. **حلقه تک‌گذر روی گفتگوها:** اسکریپت روی تمام گفتگوها و سپس روی پیام‌های اولیه هر گفتگو حلقه می‌زند، برای هر رابطه مقدار $R$ را محاسبه می‌کند، و اگر $R \ge \text{threshold}$ باشد و پیام مقابل هنوز عضو آن گفتگو نباشد، آن را به لیست افزودنی‌های گفتگو اضافه می‌کند.
4. **درج دسته‌ای و اتمیک:** عضویت‌های جدید با دستور `INSERT ... ON CONFLICT (conversation_id, message_id) DO NOTHING` در بسته‌های ۵۰۰۰تایی در جدول `conversation_message` ثبت می‌شوند.

### ۴.۴. نحوه اجرا

```bash
# پیش‌نمایش با پارامترهای ترتیبی (temporal, semantic, topic, threshold):
python "one_time_scripts/Build conversations/expand_conversations_by_relations.py" 0.15 0.45 0.40 0.65 --dry-run

# اجرای نهایی با پارامترهای ترتیبی:
python "one_time_scripts/Build conversations/expand_conversations_by_relations.py" 0.15 0.45 0.40 0.65

# یا اجرا با فلگ‌های نام‌دار:
python "one_time_scripts/Build conversations/expand_conversations_by_relations.py" \
    --temporal-weight 0.15 \
    --semantic-weight 0.45 \
    --topic-weight 0.40 \
    --threshold 0.65
```

### ۴.۵. سایر گزینه‌های CLI

| پارامتر | پیش‌فرض | توضیح |
|---|---|---|
| `--dry-run` | غیرفعال | شبیه‌سازی و نمایش کامل آمار و نمونه‌ها بدون نوشتن در پایگاه داده |
| `--batch-size` | `5000` | اندازه بسته برای درج در `conversation_message` |
| `--show-samples` | `5` | تعداد نمونه از پیام‌های پذیرفته‌شده برای نمایش |
| `--db-url` | مقدار `DATABASE_URL` یا `TORTOISE_ORM` | آدرس اختیاری اتصال به PostgreSQL |

---

## ۵. تصاویر اجرای واقعی و آمار ثبت‌شده (Execution Logs & Screenshots)

در این بخش، لاگ‌ها و تصاویر خروجی واقعی حاصل از اجرای هر دو اسکریپت روی پایگاه داده آورده شده است:

### ۵.۱. لاگ اجرای مرحله اول (`populate_reply_root_conversations.py`)

![اجرای اسکریپت ساخت گفتگوهای اولیه](./assets/populate_reply_root_conversations_run.png)

- **حالت اجرا:** `APPLY CHANGES`
- **زمان بارگذاری داده:** ۰.۴۴ ثانیه
- **خلاصه آمار:**
  - کل پیام‌های جدول: ۱۱۴,۱۲۷
  - پیام‌های دارای `reply_root_id`: ۸۵,۴۷۰
  - پیام‌های مستقل (`NULL`): ۲۸,۶۵۷
  - تعداد گفتگوهای یکتا ساخته‌شده: ۴۶,۴۸۳
    - گفتگوهای زنجیره‌ای (Thread): ۱۷,۸۲۶
    - گفتگوهای تک‌پیامی مستقل (Standalone): ۲۸,۶۵۷
  - طول گفتگوهای زنجیره‌ای (کمینه / میانگین / بیشینه): ۲ / ۴.۷۹ / ۹۱
- **نتیجه فاز ۱ (Reply-Root):**
  - گفتگوهای ایجادشده: ۱۷,۸۲۶ در ۲.۶۲ ثانیه
  - اتصالات ثبت‌شده: ۸۵,۴۷۰
- **نتیجه فاز ۲ (Standalone):**
  - گفتگوهای ایجادشده: ۲۸,۶۵۷ در ۰.۷۲ ثانیه
  - اتصالات ثبت‌شده: ۲۸,۶۵۷
- **نتیجه نهایی:**
  - زمان اتمام: ۳.۳۴ ثانیه
  - کل گفتگوهای ایجادشده: ۴۶,۴۸۳
  - کل اتصالات ثبت‌شده در `conversation_message`: ۱۱۴,۱۲۷

### ۵.۲. لاگ اجرای مرحله دوم — اجرای آزمایشی ۱ (`expand_conversations_by_relations.py`)

![اجرای اسکریپت گسترش گفتگوها با وزن‌های ترای ۱](./assets/expand_conversations_by_relations_try1.png)

> [!WARNING]
> **نکته بسیار مهم در خصوص وزن‌های اجرای اول (Try 1):**
> مقادیر استفاده‌شده در این اجرا (`temporal_weight = 0.15`، `semantic_weight = 0.45`، `topic_weight = 0.40` و `threshold = 0.65`) **صرفاً وزن‌های اولیه و آزمایشی (Try 1)** هستند. پس از ارزیابی کیفی گفتگوهای گسترش‌یافته و تحلیل نتایج پرسش‌وپاسخ (Semantic QA)، **احتمال تغییر این وزن‌ها و آستانه و اجرای مجدد اسکریپت وجود دارد**. در صورتی که تصمیم گرفته شود وزن‌ها تغییر کنند، می‌توان داده‌های جدول `conversation_message` را مجدداً با خروجی مرحله اول همگام کرده و مرحله دوم را با پارامترهای جدید تکرار نمود.

- **پارامترهای استفاده‌شده:**
  - وزن زمانی ($\tau$): `0.15`
  - وزن معنایی ($S$): `0.45`
  - وزن موضوعی ($T_{\text{norm}}$): `0.40`
  - حد آستانه ($R \ge 0.65$): `0.65`
- **مرحله بارگذاری و تحلیل:**
  - ۴۶,۴۸۳ گفتگو (۱۱۴,۱۲۷ پیام) و ۵۵۲,۹۰۲ رابطه در ۳.۱۰ ثانیه بارگذاری شدند.
  - تحلیل گراف گفتگوها در ۰.۶۰ ثانیه انجام شد.
- **خلاصه آمار ارزیابی روابط:**
  - تعداد گفتگوهای بررسی‌شده: ۴۶,۴۸۳
  - تعداد پیام‌های اولیه گفتگوها: ۱۱۴,۱۲۷
  - تعداد بررسی‌های رابطه: ۱,۱۰۵,۸۰۴
  - رد شده به دلیل نقص امتیاز (`NULL`): ۵۰,۸۶۰
  - رد شده به دلیل نرسیدن به حد آستانه ($R < 0.65$): ۱,۰۲۴,۷۰۸
  - پذیرفته‌شده بر اساس فرمول ($R \ge 0.65$): ۳۰,۲۳۶
  - پیام‌هایی که قبلاً در همان گفتگو حضور داشتند: ۳,۰۳۰
  - **پیام‌های جدید اضافه‌شده:** ۲۷,۲۰۶
  - **گفتگوهای گسترش‌یافته:** ۱۳,۲۳۵ گفتگو
- **نمونه پیام‌های اضافه‌شده پذیرفته‌شده (۵ تای اول):**
  - گفتگو #17827: پیام #25 <-> پیام #23 ($R=0.6602 \ge 0.65$)
  - گفتگو #17829: پیام #19 <-> پیام #28 ($R=0.6758 \ge 0.65$)
  - گفتگو #17829: پیام #19 <-> پیام #29 ($R=0.7067 \ge 0.65$)
  - گفتگو #17829: پیام #26 <-> پیام #30 ($R=0.6837 \ge 0.65$)
  - گفتگو #17829: پیام #39 <-> پیام #48 ($R=0.6579 \ge 0.65$)
- **مرحله ثبت نهایی:**
  - درج ۲۷,۲۰۶ رابطه جدید در بسته‌های ۵,۰۰۰تایی در ۰.۸۷ ثانیه انجام شد.
  - مجموع کل اتصالات جدول `conversation_message` پس از این اجرا به **۱۴۱,۳۳۳** رکورد رسید.

---

## ۶. ترتیب پیشنهادی اجرا و نکات ایمنی

1. **اجرای مایگریشن:** ابتدا در `client/backend` دستور `aerich upgrade` را اجرا کنید تا جداول `conversation` و `conversation_message` ساخته شوند.
2. **اجرای مرحله اول:** اسکریپت `populate_reply_root_conversations.py` را (ترجیحاً ابتدا با `--dry-run`) اجرا کنید.
3. **اجرای مرحله دوم:** اسکریپت `expand_conversations_by_relations.py` را با ۴ مقدار دلخواه (مثلاً `0.15 0.45 0.40 0.65`) ابتدا با `--dry-run` برای بررسی تعداد پیام‌های اضافه‌شده و سپس بدون `--dry-run` برای ثبت نهایی اجرا کنید.
4. **ایمنی در برابر اجرای مجدد:** هر دو اسکریپت از `ON CONFLICT DO NOTHING` استفاده می‌کنند؛ با این حال توجه داشته باشید که اگر مرحله دوم را چند بار پشت سر هم با آستانه‌های کاهشی اجرا کنید، پیام‌های اضافه‌شده در اجرای قبلی به عنوان پیام‌های موجود در گفتگو در اجرای بعدی نیز بررسی خواهند شد.
