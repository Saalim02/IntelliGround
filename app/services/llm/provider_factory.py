from __future__ import annotations

import os
from dataclasses import dataclass
from threading import Lock
from urllib.parse import urlsplit

from app.services.llm.base import LLMProviderError
from app.services.llm.evon_provider import EVON_DEFAULT_BASE_URL, EVON_DEFAULT_MODEL, create_evon_llm
from app.services.llm.fallback import FallbackChatModel, ProviderCircuit
from app.services.llm.openai_provider import create_openai_llm

_circuit_lock = Lock()
_circuits = {}


def _enabled(name: str) -> bool:
    return os.getenv(name, "true").strip().lower() in {"1", "true", "yes", "on"}


def _evon_key(base_url: str) -> str:
    explicit = os.getenv("EVON_API_KEY", "").strip()
    # Never forward a speech key to a custom upstream.
    if base_url.rstrip("/") == EVON_DEFAULT_BASE_URL:
        return explicit or os.getenv("GNANI_API_KEY", "").strip()
    return explicit


@dataclass(frozen=True)
class ProviderSettings:
    primary: str
    fallback: str
    openai_model: str
    evon_model: str
    evon_base_url: str
    primary_timeout: float
    fallback_timeout: float
    max_retries: int

    @classmethod
    def from_env(cls) -> "ProviderSettings":
        primary = os.getenv("LLM_PRIMARY_PROVIDER", "evon").strip().lower()
        fallback = os.getenv("LLM_FALLBACK_PROVIDER", "openai").strip().lower()
        if primary not in {"openai", "evon"} or fallback not in {"openai", "evon"}:
            raise LLMProviderError("Unsupported LLM provider configuration.", category="provider_configuration_error")
        try:
            timeout = os.getenv("LLM_REQUEST_TIMEOUT_SECONDS") or "30"
            primary_timeout = float(os.getenv("LLM_PRIMARY_TIMEOUT_SECONDS") or timeout)
            fallback_timeout = float(os.getenv("LLM_FALLBACK_TIMEOUT_SECONDS") or timeout)
            retries = int(os.getenv("LLM_MAX_RETRIES", "1"))
        except ValueError as exc:
            raise LLMProviderError("Invalid LLM retry or timeout configuration.", category="provider_configuration_error") from exc
        if not (0 < primary_timeout <= 300 and 0 < fallback_timeout <= 300 and 0 <= retries <= 3):
            raise LLMProviderError("Invalid LLM retry or timeout configuration.", category="provider_configuration_error")
        return cls(
            primary, fallback, os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
            os.getenv("EVON_MODEL") or EVON_DEFAULT_MODEL,
            os.getenv("EVON_BASE_URL") or EVON_DEFAULT_BASE_URL,
            primary_timeout, fallback_timeout, retries,
        )


def _make(name: str, settings: ProviderSettings, *, openai_api_key: str, timeout: float):
    try:
        if name == "openai":
            return create_openai_llm(api_key=openai_api_key or os.getenv("OPENAI_API_KEY", ""), model=settings.openai_model, timeout=timeout, max_retries=0)
        return create_evon_llm(api_key=_evon_key(settings.evon_base_url), base_url=settings.evon_base_url, model=settings.evon_model, timeout=timeout, max_retries=0)
    except LLMProviderError as exc:
        return LLMProviderError(str(exc), category=exc.category)


def get_provider_gateway(openai_api_key: str = "", metadata_sink=None):
    settings = ProviderSettings.from_env()
    primary = _make(settings.primary, settings, openai_api_key=openai_api_key, timeout=settings.primary_timeout)
    fallback = None
    if settings.fallback != settings.primary and _enabled("LLM_FALLBACK_ENABLED"):
        fallback = _make(settings.fallback, settings, openai_api_key=openai_api_key, timeout=settings.fallback_timeout)
    circuit = None
    if settings.primary == "evon" and fallback is not None and _enabled("LLM_CIRCUIT_BREAKER_ENABLED"):
        with _circuit_lock:
            circuit = _circuits.setdefault((settings.evon_base_url, settings.evon_model), ProviderCircuit(3, 30))
    return FallbackChatModel(
        primary=primary,
        fallback=fallback,
        primary_name=settings.primary,
        fallback_name=settings.fallback if fallback is not None else None,
        primary_model=settings.evon_model if settings.primary == "evon" else settings.openai_model,
        fallback_model=(settings.evon_model if settings.fallback == "evon" else settings.openai_model) if fallback is not None else None,
        metadata_sink=metadata_sink,
        retries=settings.max_retries,
        circuit=circuit,
    )


def provider_status() -> dict:
    settings = ProviderSettings.from_env()
    return {
        "primary_provider": settings.primary,
        "fallback_provider": settings.fallback,
        "openai_model": settings.openai_model,
        "evon_model": settings.evon_model,
        "evon_base_url_configured": bool(urlsplit(settings.evon_base_url).hostname),
        "openai_key_configured": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        "evon_key_configured": bool(_evon_key(settings.evon_base_url)),
        "fallback_enabled": _enabled("LLM_FALLBACK_ENABLED") and settings.primary != settings.fallback,
    }
