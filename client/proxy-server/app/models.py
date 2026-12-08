from tortoise import fields
from tortoise.models import Model


class ProviderSection(Model):
    """Represents a configured LLM provider endpoint (supporting one or multiple API keys)."""

    id = fields.IntField(primary_key=True)
    name = fields.CharField(max_length=255, unique=True, index=True)
    base_url = fields.TextField()
    api_key = fields.TextField()
    proxy_urls = fields.TextField(default="")
    model = fields.CharField(max_length=255, index=True)
    is_active = fields.BooleanField(default=True)
    priority = fields.IntField(default=0)
    max_retries = fields.IntField(default=3)
    timeout_seconds = fields.IntField(default=120)
    tpm_limit = fields.IntField(default=0)
    rpm_limit = fields.IntField(default=0)
    cooldown_seconds = fields.IntField(default=60)
    created_at = fields.DatetimeField(auto_now_add=True)
    updated_at = fields.DatetimeField(auto_now=True)

    class Meta:
        table = "provider_sections"


class ProxyLog(Model):
    """Log entry for a single proxy attempt against a provider section and key slot."""

    id = fields.IntField(primary_key=True)
    request_id = fields.UUIDField(index=True)
    section_id = fields.IntField(null=True)
    section_name = fields.CharField(max_length=255, null=True)
    key_hint = fields.CharField(max_length=32, null=True)
    proxy_hint = fields.CharField(max_length=128, null=True)
    endpoint = fields.CharField(max_length=255)
    request_model = fields.CharField(max_length=255, null=True)
    resolved_model = fields.CharField(max_length=255, null=True)
    request_body = fields.JSONField(null=True)
    response_body = fields.JSONField(null=True)
    status_code = fields.IntField(null=True)
    is_success = fields.BooleanField(default=False)
    error_message = fields.TextField(null=True)
    latency_ms = fields.IntField(null=True)
    tokens_prompt = fields.IntField(null=True)
    tokens_completion = fields.IntField(null=True)
    created_at = fields.DatetimeField(auto_now_add=True, index=True)

    class Meta:
        table = "proxy_logs"
