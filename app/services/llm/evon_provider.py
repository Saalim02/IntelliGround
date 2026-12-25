"""Gnani's OpenAI-compatible Chat Completions integration."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from app.services.llm.base import LLMProviderError

EVON_DEFAULT_MODEL = "evon-v3.5"
EVON_DEFAULT_BASE_URL = "https://api.vachana.ai/v1"


def create_evon_llm(*, api_key: str, base_url: str, model: str, timeout: float, max_retries: int):
    key = str(api_key or "").strip()
    url = str(base_url or "").strip()
    if not key:
        raise LLMProviderError("Evon credentials are not configured.", category="provider_configuration_error")
    if not url:
        raise LLMProviderError("Evon base URL is not configured.", category="provider_configuration_error")
    if not model.strip():
        raise LLMProviderError("Evon model is not configured.", category="provider_configuration_error")
    return ChatOpenAI(
        model=model, temperature=0, api_key=key, base_url=url, timeout=timeout,
        max_retries=max_retries, use_responses_api=False,
        reasoning_effort="none" if model == EVON_DEFAULT_MODEL else None,
    )
