"""Provider-neutral types and safe error classification."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderMetadata:
    provider: str
    model: str
    request_id: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    token_usage_available: bool = False
    duration_ms: float | None = None
    retry_count: int = 0
    token_usage: dict | None = None
    task: str | None = None
    response_language: str | None = None
    language_recovery_attempted: bool = False
    language_corrected: bool = False
    language_recovery_ms: float | None = None


class LLMProviderError(RuntimeError):
    """Safe provider error; details are intentionally not exposed to callers."""

    def __init__(self, message: str, *, category: str, retryable: bool = False):
        super().__init__(message)
        self.category = category
        self.retryable = retryable


def classify_provider_exception(exc: Exception) -> tuple[str, bool]:
    """Return a non-sensitive category and whether fallback is appropriate."""
    if isinstance(exc, LLMProviderError):
        return exc.category, exc.retryable
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body = body.get("error") or body.get("detail") or body
    code = str(body.get("code") or body.get("error_code") or body.get("type") or "").lower() if isinstance(body, dict) else ""
    if code in {"content_filter", "content_policy_violation", "safety_refusal"}:
        return "safety_refusal", False
    if code == "upstream_timeout":
        return "timeout", True
    if status in (401, 403):
        return "provider_authentication_error", False
    if status == 404:
        return "model_unavailable", False
    if status == 429:
        return ("quota_exhausted", False) if "quota" in code else ("rate_limited", True)
    if isinstance(status, int) and status >= 500:
        return "provider_server_error", True
    if status == 400 and code in {"context_length_exceeded", "unsupported_parameter", "unsupported_value", "unsupported_response_format"}:
        return "unsupported_capability", False
    if isinstance(status, int) and 400 <= status < 500:
        return "provider_request_rejected", False
    name = type(exc).__name__.lower()
    if "refusal" in name or "contentfilter" in name:
        return "safety_refusal", False
    text = str(exc).lower()
    if "timeout" in name or "timeout" in text:
        return "timeout", True
    if "connection" in name or "connect" in text:
        return "connection_failure", True
    if any(code in text for code in ("429", "rate limit", "rate_limit")):
        return "rate_limited", True
    if any(code in text for code in ("500", "502", "503", "504", "server error")):
        return "provider_server_error", True
    if isinstance(exc, NotImplementedError):
        return "unsupported_capability", False
    if "validationerror" in name or "outputparser" in name or "structured output" in text or "jsondecode" in name or "json decode" in text or "parsing" in text:
        return "invalid_provider_response", True
    if "authentication" in name or "unauthorized" in text or "401" in text or "403" in text:
        return "provider_authentication_error", False
    if "configuration" in name or "missing" in text:
        return "provider_configuration_error", False
    return "provider_error", False
