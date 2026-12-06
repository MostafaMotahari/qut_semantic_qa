# اسکریپت استخراج ادعاها، موجودیت‌ها و موضوعات گفتگوها (Extract Conversation Claims)

## ۱. هدف

این مرحله پس از ساخت و گسترش گفتگوها (`Conversation`) اجرا می‌شود. اسکریپت [`extract_claims.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/extract_claims.py) برای هر گفتگو:

1. پیام‌های گفتگو را به ترتیب زمانی به صورت نوبت‌بندی‌شده (`[1]`, `[2]`, ...) به هم زنجیره می‌کند تا یک متن یکپارچه (`conversation_text`) ساخته شود.
2. فهرست کامل موجودیت‌ها (`ConversationEntity`) و موضوعات (`ConversationTopic`) فعلی پایگاه داده را همراه با متن گفتگو در قالب یک JSON ساختاریافته به اندپوینت استاندارد OpenAI (`/v1/chat/completions`) ارسال می‌کند.
3. موضوعات را در قالب اسلاگ‌های `snake_case` انگلیسی (مانند `exam_difficulty`، `teaching_quality`، `grading_fairness`) و احساس را به صورت دسته‌ای (`positive`, `negative`, `neutral`, `mixed`) استخراج می‌کند.
4. پیشرفت اجرا را با مکانیزم Checkpoint اتمیک + فایل ژورنال JSONL ذخیره می‌کند تا در صورت قطع اجرا یا خرابی (Corruption) هیچ پیشرفتی از بین نرود.

---

## ۲. ساختار ورودی و خروجی ساختاریافته (Structured JSON)

### ۲.۱. ورودی به مدل (`user` message JSON)
```json
{
  "conversation_id": 42,
  "conversation_text": "[1 | 2026-09-29 10:00 | علی]: ...\n[2 | 2026-09-29 10:02 | سارا | reply to [1]]: ...",
  "existing_entities": [
    {"id": 7, "canonical_name": "دکتر فیروزی", "entity_type": "professor", "description": "استاد دانشکده برق"}
  ],
  "existing_topics": [
    {"id": 3, "name": "teaching_quality", "description": "کیفیت تدریس و انتقال مفاهیم در کلاس", "parent_id": null}
  ]
}
```

### ۲.۲. خروجی مدل (اعتبارسنجی با Pydantic و JSON Schema)
- `new_entities`: موجودیت‌های جدید پیشنهادی (`canonical_name`, `entity_type`, `description`)
- `new_topics`: موضوعات جدید در قالب `snake_case` (`name`, `description`, `parent_topic_id`, `parent_topic_name`)
- `claims`: فهرست ادعاها (`claim_text`, `claim_type`, `evidence_basis`, `sentiment`, `source_turns`, `entities` + `confidence`, `topics` + `confidence`). مقادیر `source_turns` (شماره پیام‌های `[1]`, `[2]`, ... در متن زنجیره‌شده) به صورت قطعی به `Message.id` نگاشت و در رابطه چند-به-چند `ConversationClaim.source_messages` (`conversation_claim_source_message`) ذخیره می‌شوند (شماره‌های نامعتبر به صورت امن نادیده گرفته می‌شوند).

---

## ۳. سیستم Checkpoint و بازیابی در برابر خرابی (Corruption Recovery)

اسکریپت از دو فایل مکمل برای حفظ پیشرفت استفاده می‌کند:

1. **`extraction_checkpoint.json` (+ نسخه پشتیبان `.bak`):** به صورت اتمیک (نوشتن در `.tmp`، `fsync`، انتقال قبلی به `.bak` و `os.replace`) ذخیره می‌شود تا هیچ‌گاه فایل نیمه‌کاره روی دیسک نماند.
2. **`extraction_journal.jsonl`:** پس از هر گفتگو یک خط JSON کامل و `fsync` شده ثبت می‌کند.

در شروع مجدد:
- اگر فایل `extraction_checkpoint.json` آسیب دیده باشد، اسکریپت به صورت خودکار به `.bak` برمی‌گردد و سپس خطوط سالم `extraction_journal.jsonl` را بازپخش (`replay`) می‌کند (و خطوط آسیب‌دیده احتمالی انتهای ژورنال را بدون کرش نادیده می‌گیرد).
- گفتگوهای ناموفق در `failed_ids` ثبت می‌شوند و با فلگ `--retry-failed` قابل اجرای مجدد هستند.

---

## ۴. نحوه اجرا، تنظیم مدل/کلید و دیباگ

مقدار `model`، `api_key` و `url` را می‌توانید به هر سه روش زیر تنظیم کنید (اولویت از بالا به پایین):
1. فلگ‌های خط فرمان: `--url` (`-u`)، `--model` (`-m`)، `--api-key` (`-k`) و `--auth-header` (`bearer` | `x-api-key` | `both`)
2. فایل `.env` (در پوشه اسکریپت، `client/backend/.env`، ریشه پروژه یا مسیر دلخواه با `--env-file`) و متغیرهای محیطی:
   `OPENAI_API_URL`، `OPENAI_MODEL`، `OPENAI_API_KEY`، `OPENAI_AUTH_HEADER`
3. مقادیر پیش‌فرض ابتدای فایل [`extract_claims.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/extract_claims.py) (`API_URL`, `MODEL`, `API_KEY`)

```bash
# اجرای آزمایشی روی ۳ گفتگو با مشخص کردن مستقیم URL، مدل و API Key:
python "one_time_scripts/Extract conversation claims/extract_claims.py" \
    --url https://api.openai.com/v1 \
    --model gpt-4o-mini \
    --api-key "sk-..." \
    --limit 3 \
    --dry-run \
    --verbose

# اجرای اصلی با ذخیره Checkpoint پس از هر گفتگو:
python "one_time_scripts/Extract conversation claims/extract_claims.py" \
    --url http://127.0.0.1:8200/v1/chat/completions \
    --model general \
    --api-key "your-key" \
    --concurrency 1 \
    --batch-size 50

# تلاش مجدد فقط برای گفتگوهای خطادار ثبت‌شده در Checkpoint:
python "one_time_scripts/Extract conversation claims/extract_claims.py" --retry-failed
```

---

## ۵. استراتژی محدودیت Context Window و ذخیره پیشرفت غیرترتیبی با Redis

### ۵.۱. چرا بدون Truncation و بدون Checkpoint ترتیبی؟
هنگام استفاده از مدل‌هایی با پنجره کانتکست محدود (مثلاً `10,000` توکن):
- هیچ گفتگویی **نباید Truncate یا تکه‌تکه شود**؛ چون بریدن بخشی از گفتگو باعث از دست رفتن زمینه یا ادعاهای کلیدی می‌شود.
- اگر پرامپت کامل یک گفتگو (شامل `SYSTEM_PROMPT` + متن کامل گفتگو + `existing_entities` + `existing_topics` + `json_schema`) در پنجره کانتکست مدل فعلی جا نشود، آن گفتگو در این مرحله **رها و به بعد موکول (`deferred`)** می‌شود تا در مرحله بعد با یک مدل قوی‌تر (مثلاً `32K` یا `128K`) پردازش شود.
- از آنجا که گفتگوهای کوچک پردازش و گفتگوهای بزرگ رد می‌شوند، پیشرفت دیگر **ترتیبی (`last_conversation_id`) نیست** و استفاده از یک نشانگر عددی ساده باعث از قلم افتادن گفتگوهای بزرگِ میانی می‌شود.

### ۵.۲. محاسبه محافظه‌کارانه توکن، Headroom و مدیریت خطای سرور
- با فلگ `--max-context-window <N>` (مثلاً `--max-context-window 10000`):
  1. ابتدا سهمیه خروجی (`--reserve-output-tokens`، به صورت پیش‌فرض برابر `--max-tokens`) از `max_context_window` کم می‌شود؛ چون سرورهای OpenAI/vLLM/llama.cpp مجموع `prompt_tokens + max_tokens <= context_window` را بررسی می‌کنند.
  2. سپس یک حاشیه امنیت (`--context-headroom-ratio`، پیش‌فرض `0.15` یعنی `15%`) کسر می‌شود تا خطای تخمین بین توکنایزرهای مختلف (به‌ویژه برای متن فارسی) باعث Overflow نشود.
  3. تابع `estimate_payload_tokens` از تخمین آگاه به اسکریپت استفاده می‌کند (~`3.2` کاراکتر به ازای هر توکن برای ASCII/JSON و ~`1.5` کاراکتر به ازای هر توکن برای حروف فارسی/غیراسکی) روی کل `SYSTEM_PROMPT + user JSON + schema`.
  4. اگر پیش‌بینی از حد مجاز بیشتر بود **یا** سرور در عمل خطای سرریز کانتکست (`400`/`413`/`422` شامل عباراتی مثل `context length` یا `too many tokens`) برگرداند، گفتگو بدون Retry اضافی به وضعیت `deferred` می‌رود و **هرگز** در لیست پردازش‌شده‌ها ثبت نمی‌شود تا هیچ گفتگویی از دست نرود.

### ۵.۳. ساختار کلیدها در Redis و اجرای دومرحله‌ای
با `--state-backend auto` (پیش‌فرض)، اسکریپت به محض دسترسی به Redis از کلیدهای زیر (با پیشوند `--redis-prefix`، پیش‌فرض `qut_claim_extraction`) استفاده می‌کند (و در صورت در دسترس نبودن Redis به فایل Checkpoint محلی برمی‌گردد):

- `qut_claim_extraction:processed_ids` (**Redis `SET`**): شناسه‌های گفتگوهایی که کاملاً پردازش شده‌اند (اعم از گفتگوهای دارای ادعا یا گفتگوهای خالی/`skipped`). بررسی عضویت در هر دسته با یک دستور `SMISMEMBER` در زمان $O(1)$ انجام می‌شود.
- `qut_claim_extraction:skipped_empty_ids` (**Redis `SET`**): گفتگوهای خالی یا بسیار کوتاه.
- `qut_claim_extraction:deferred_context` (**Redis `HASH`**): نگاشت `conversation_id -> estimated_tokens` برای گفتگوهایی که به‌خاطر بزرگی پرامپت موقتاً کنار گذاشته شده‌اند (**وارد `processed_ids` نمی‌شوند**).
- `qut_claim_extraction:failed_ids` (**Redis `SET`**) و `failed_errors` (**Redis `HASH`**): خطاهای غیرکانتکستی جهت اجرای مجدد با `--retry-failed`.
- `qut_claim_extraction:stats` (**Redis `HASH`**): شمارنده‌های تجمعی پیشرفت.

### ۵.۴. راه‌اندازی Redis و جریان دو مرحله‌ای (Small Model → Large Model)

```bash
# ۱. اجرای Redis محلی با AOF persistence:
docker run -d --name redis -p 127.0.0.1:6379:6379 -v redis_data:/data redis:latest redis-server --appendonly yes

# ۲. مرحله اول با مدل 10K (پیشنهاد می‌شود --max-tokens را متناسب با خروجی JSON تنظیم کنید، مثلاً 2048):
python "one_time_scripts/Extract conversation claims/extract_claims.py" \
    --url http://127.0.0.1:8200/v1/chat/completions \
    --model small-10k-model \
    --max-context-window 10000 \
    --max-tokens 2048 \
    --context-headroom-ratio 0.15

# ۳. مرحله دوم با مدل قوی‌تر (تمام IDهای پردازش‌شده در مرحله ۱ از طریق Redis به صورت خودکار رد می‌شوند):
python "one_time_scripts/Extract conversation claims/extract_claims.py" \
    --url https://api.openai.com/v1 \
    --model gpt-4o \
    --api-key "sk-..." \
    --max-context-window 128000

# پاک‌سازی کامل Redis در پایان پروژه (در صورت نیاز):
docker rm -f redis && docker volume rm redis_data
```

---

## ۶. پایپ‌لاین آفلاین برای انتقال کم‌حجم به سرور GPU ([`offline_pipeline/`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline))

برای کاهش حجم انتقال روی شبکه کند، زیرپوشه [`offline_pipeline/`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline) دقیقاً همان منطق، پرامپت و اسکیمای [`extract_claims.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/extract_claims.py) را در ۴ مرحله جداگانه ارائه می‌دهد (جزئیات کامل در [`Offline Pipeline.md`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/Offline%20Pipeline.md)):

1. [`1_export_conversations.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/1_export_conversations.py): استخراج فقط بخش وابسته به هر گفتگو (متن زنجیره‌شده گفتگوهای استخراج‌نشده) در فایل Minified JSON (با پشتیبانی `.gz`) به‌همراه فایل‌های اولیه `entities.json` و `topics.json`.
2. [`2_generate_prompts.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/2_generate_prompts.py): باز کردن فایل Minified روی سرور GPU و تولید فایل JSONL پرامپت‌ها (با Header اسکیما + Placeholder برای موجودیت‌ها و موضوعات).
3. [`catalog_helpers.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/catalog_helpers.py): ماژول پایتون خالص (بدون نیاز به دیتابیس) با دقیقاً سه تابع `get_prompt`، `create_entity` و `create_topic` برای تزریق آخرین کاتالوگ محلی و ثبت موارد جدید.
4. [`4_restore_to_db.py`](file:///home/mousiol/Projects/qut_semantic_qa/one_time_scripts/Extract%20conversation%20claims/offline_pipeline/4_restore_to_db.py): بازگرداندن خروجی مدل (`JSONL` یا پوشه فایل‌های `.json`)، تطبیق و نگاشت مجدد IDهای `entities.json` / `topics.json` و استخراج قطعی `source_messages` (M2M) از روی Postgres محلی.
