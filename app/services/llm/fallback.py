"""Shared generation routing and recovery for LangChain callers."""

import logging
import os
import random
import time
from concurrent.futures import CancelledError
from contextvars import ContextVar
from threading import Lock
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import message_chunk_to_message
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from app.services.llm.base import LLMProviderError, ProviderMetadata, classify_provider_exception

logger = logging.getLogger(__name__)
generation_is_current = ContextVar("generation_is_current", default=None)
_FALLBACK_CATEGORIES = {
    "timeout", "connection_failure", "rate_limited", "quota_exhausted",
    "provider_server_error", "invalid_provider_response", "provider_authentication_error",
    "provider_configuration_error", "model_unavailable", "unsupported_capability",
    "wrong_language", "invalid_grounding",
}


class ProviderCircuit:
    """Allow one recovery probe per process when the cooldown elapses."""

    def __init__(self, threshold: int, cooldown: float):
        self.threshold = threshold
        self.cooldown = cooldown
        self.failures = 0
        self.reopen_at = 0.0
        self.probing = False
        self.epoch = 0
        self.lock = Lock()

    def acquire(self):
        with self.lock:
            if not self.reopen_at:
                return self.epoch, "closed"
            if self.probing or time.monotonic() < self.reopen_at:
                return None, "open"
            self.probing = True
            return self.epoch, "half_open"

    def finish(self, epoch, state, failed):
        with self.lock:
            if epoch != self.epoch:
                return
            if state == "half_open":
                self.probing = False
            if failed is None:
                return
            if not failed:
                self.failures = 0
                self.reopen_at = 0.0
                return
            self.failures += 1
            if self.failures >= self.threshold:
                self.reopen_at = time.monotonic() + self.cooldown
                self.epoch += 1


def _check_cancelled():
    current = generation_is_current.get()
    if current is not None and not current():
        raise CancelledError()


def _validate_message(message):
    metadata = getattr(message, "response_metadata", {})
    if metadata.get("finish_reason") == "content_filter" or getattr(message, "additional_kwargs", {}).get("refusal"):
        raise LLMProviderError("Generation was declined by a safety policy.", category="safety_refusal")
    content = getattr(message, "content", "")
    if isinstance(content, list):
        content = "".join(
            part if isinstance(part, str) else str(part.get("text") or "")
            for part in content if isinstance(part, str) or (
                isinstance(part, dict) and part.get("type") in {"text", "output_text"}
            )
        )
        message = message.model_copy(update={"content": content})
    if not isinstance(content, str) or not content.strip() or metadata.get("finish_reason") == "length":
        raise LLMProviderError("Provider returned empty or incomplete output.", category="invalid_provider_response", retryable=True)
    return message


class FallbackChatModel(BaseChatModel):
    primary: object = Field(exclude=True, repr=False)
    fallback: object | None = Field(default=None, exclude=True, repr=False)
    primary_name: str
    fallback_name: str | None = None
    primary_model: str
    fallback_model: str | None = None
    metadata_sink: object = Field(default=None, exclude=True, repr=False)
    retries: int = 0
    circuit: object = Field(default=None, exclude=True, repr=False)

    @property
    def _llm_type(self):
        return "intelliground-provider-gateway"

    def _attempt(self, model, call, name, request_id, task):
        for attempt in range(self.retries + 1):
            _check_cancelled()
            try:
                if isinstance(model, LLMProviderError):
                    raise model
                result = call(model, attempt)
                _check_cancelled()
                return result, attempt
            except CancelledError:
                raise
            except Exception as exc:
                _check_cancelled()
                category, retryable = classify_provider_exception(exc)
                logger.info("llm attempt_failed request_id=%s task=%s provider=%s category=%s retry_count=%d",
                            request_id, task, name, category, attempt)
                if not retryable or attempt == self.retries:
                    raise LLMProviderError("Language model service is unavailable.", category=category) from None
                time.sleep(random.uniform(0.1, 0.25) * 2**attempt)

    def _route(self, call, task, language=None):
        started = time.monotonic()
        request_id = uuid4().hex
        _check_cancelled()
        epoch, state = self.circuit.acquire() if self.circuit else (0, "disabled")
        reason = None
        failed = None
        try:
            if epoch is None:
                reason = "circuit_open"
            else:
                result, retries = self._attempt(self.primary, call, self.primary_name, request_id, task)
                failed = False
        except LLMProviderError as exc:
            if exc.category not in _FALLBACK_CATEGORIES:
                failed = False
                raise
            failed = exc.category not in {"wrong_language", "invalid_grounding"}
            if self.fallback is None:
                raise
            reason = exc.category
        finally:
            if self.circuit and epoch is not None:
                self.circuit.finish(epoch, state, failed)
        name, model = self.primary_name, self.primary_model
        if reason:
            if self.fallback is None:
                raise LLMProviderError("Language model service is unavailable.", category=reason)
            name, model = self.fallback_name, self.fallback_model
            logger.info("llm fallback request_id=%s task=%s reason=%s circuit=%s", request_id, task, reason, state)
            result, retries = self._attempt(self.fallback, call, name, request_id, task)
        raw = result.get("raw") if isinstance(result, dict) else result
        usage = getattr(raw, "usage_metadata", None)
        first_token_ms = getattr(raw, "response_metadata", {}).get("first_token_ms")
        latency = (time.monotonic() - started) * 1000
        recovery_attempted = getattr(raw, "response_metadata", {}).get("language_recovery_attempted", False)
        language_corrected = getattr(raw, "response_metadata", {}).get("language_corrected", False)
        recovery_ms = getattr(raw, "response_metadata", {}).get("language_recovery_ms")
        metadata = ProviderMetadata(
            name or "unknown", model or "unknown", request_id=request_id,
            fallback_triggered=bool(reason), fallback_reason=reason,
            token_usage_available=bool(usage), token_usage=usage,
            duration_ms=latency, retry_count=retries, task=task, response_language=language,
            language_recovery_attempted=recovery_attempted, language_corrected=language_corrected,
            language_recovery_ms=recovery_ms,
        )
        logger.info(
            "llm complete request_id=%s task=%s primary=%s provider=%s model=%s fallback=%s reason=%s circuit=%s retry_count=%d duration_ms=%.1f first_token_ms=%s language=%s recovery_attempted=%s language_corrected=%s language_recovery_ms=%s validation=passed usage=%s",
            request_id, task, self.primary_name, name, model, bool(reason), reason, state,
            retries, latency, first_token_ms, language, recovery_attempted, language_corrected, recovery_ms, usage,
        )
        if self.metadata_sink:
            self.metadata_sink(metadata)
        return result

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        validator = kwargs.pop("output_validator", None)
        task = kwargs.pop("generation_task", "completion")
        language = kwargs.pop("generation_language", None)

        recover_language = kwargs.pop("language_recovery", None)
        recovery_categories = kwargs.pop("language_recovery_categories", ("wrong_language",))
        recovery_attempts = set()
        recovery_ms = 0.0

        def invoke(model, attempt):
            nonlocal recovery_ms
            def complete(prompt_messages, **overrides):
                _check_cancelled()
                options = {**kwargs, **overrides}
                options = {key: value for key, value in options.items() if value is not None}
                if generation_is_current.get() is not None and hasattr(model, "stream"):
                    raw = self._collect_stream(model, prompt_messages, stop, options)
                else:
                    raw = model.invoke(prompt_messages, stop=stop, **options)
                _check_cancelled()
                return _validate_message(raw)

            response = complete(messages)
            corrected = False
            if validator:
                try:
                    validator(response)
                except LLMProviderError as exc:
                    if exc.category not in recovery_categories or recover_language is None:
                        raise
                    # Each provider may recover once. A content failure after
                    # recovery advances to fallback without replaying the same draft.
                    provider_id = id(model)
                    if provider_id in recovery_attempts:
                        raise LLMProviderError("Wrong response language.", category="wrong_language") from None
                    recovery_attempts.add(provider_id)
                    logger.info("llm language_recovery task=%s language=%s", task, language)
                    try:
                        recovery_start = time.monotonic()
                        try:
                            response = recover_language(response, complete)
                        finally:
                            recovery_ms += (time.monotonic() - recovery_start) * 1000
                        _check_cancelled()
                        validator(response)
                    except LLMProviderError as recovery_error:
                        if recovery_error.category in {"wrong_language", "invalid_grounding", "invalid_provider_response"}:
                            raise LLMProviderError(
                                "Language recovery validation failed.", category=recovery_error.category
                            ) from None
                        raise
                    corrected = True
            if recovery_attempts:
                response.response_metadata["language_recovery_attempted"] = True
                response.response_metadata["language_corrected"] = corrected
                response.response_metadata["language_recovery_ms"] = round(recovery_ms, 1)
            return response

        response = self._route(invoke, task, language)
        return ChatResult(generations=[ChatGeneration(message=response)])

    def _collect_stream(self, model, messages, stop, options):
        """Validate a complete turn before any candidate reaches voice playback."""
        started = time.monotonic()
        deadline = float(getattr(model, "request_timeout", None) or 30)
        first_token_timeout = min(deadline, float(os.getenv("LLM_FIRST_TOKEN_TIMEOUT_SECONDS") or 15))
        chunks = model.stream(messages, stop=stop, timeout=first_token_timeout, stream_usage=True, **options)
        combined = None
        first_token = None
        try:
            for chunk in chunks:
                _check_cancelled()
                elapsed = time.monotonic() - started
                if elapsed > deadline or (first_token is None and elapsed > first_token_timeout):
                    raise TimeoutError("Generation stream deadline exceeded.")
                if first_token is None and chunk.content:
                    first_token = elapsed
                combined = chunk if combined is None else combined + chunk
        finally:
            chunks.close()
        if combined is None or combined.response_metadata.get("finish_reason") not in {"stop", "content_filter", "length"}:
            raise LLMProviderError("Provider stream ended before completion.", category="invalid_provider_response", retryable=True)
        message = message_chunk_to_message(combined)
        message.response_metadata["first_token_ms"] = round(first_token * 1000, 1) if first_token is not None else None
        return message

    def with_structured_output(self, schema, *, include_raw=False, **kwargs):
        validator = kwargs.pop("structured_validator", None)
        def invoke(value):
            def structured(model, attempt):
                options = dict(kwargs)
                if model is self.primary and self.primary_name == "evon":
                    options.setdefault("method", "json_schema")
                result = model.with_structured_output(schema, include_raw=True, **options).invoke(value)
                if isinstance(result, dict) and "parsed" in result:
                    raw = result.get("raw")
                    if raw is not None:
                        metadata = getattr(raw, "response_metadata", {})
                        if metadata.get("finish_reason") == "content_filter" or getattr(raw, "additional_kwargs", {}).get("refusal"):
                            raise LLMProviderError("Generation was declined by a safety policy.", category="safety_refusal")
                    if result.get("parsing_error") or result["parsed"] is None:
                        raise LLMProviderError("Invalid structured response.", category="invalid_provider_response", retryable=True)
                    if validator:
                        validator(result["parsed"])
                    return result
                if result is None:
                    raise LLMProviderError("Missing structured response.", category="invalid_provider_response", retryable=True)
                if validator:
                    validator(result)
                return {"parsed": result, "raw": None, "parsing_error": None}

            result = self._route(structured, getattr(schema, "__name__", "structured_output"))
            return result if include_raw else result["parsed"]

        return RunnableLambda(invoke)
