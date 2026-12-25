import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Barrier
import json
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.services.llm.base import LLMProviderError, classify_provider_exception
from app.services.llm.evon_provider import create_evon_llm
from app.services.llm.fallback import FallbackChatModel, ProviderCircuit, generation_is_current
from app.services.language_registry import LANGUAGE_CODES, is_language_supported_text
from app.services.llm.provider_factory import ProviderSettings, get_provider_gateway


def test_default_provider_configuration_is_evon(monkeypatch):
    monkeypatch.delenv("LLM_PRIMARY_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_PROVIDER", raising=False)
    settings = ProviderSettings.from_env()
    assert settings.primary == "evon"
    assert settings.fallback == "openai"
    assert settings.openai_model == "gpt-4o-mini"


def test_evon_requires_explicit_credentials_and_endpoint():
    with pytest.raises(LLMProviderError, match="Evon credentials"):
        create_evon_llm(api_key="", base_url="https://example.invalid", model="gnani-evon-v3.3", timeout=60, max_retries=1)
    with pytest.raises(LLMProviderError, match="Evon base URL"):
        create_evon_llm(api_key="secret", base_url="", model="gnani-evon-v3.3", timeout=60, max_retries=1)


def test_factory_selects_evon_without_leaking_key(monkeypatch):
    monkeypatch.setenv("LLM_PRIMARY_PROVIDER", "evon")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "openai")
    monkeypatch.setenv("EVON_API_KEY", "evon-secret")
    monkeypatch.setenv("EVON_BASE_URL", "https://evon.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    gateway = get_provider_gateway("request-openai-key")
    assert gateway.primary.model_name == "evon-v3.5"
    assert gateway.primary.openai_api_key.get_secret_value() == "evon-secret"
    assert gateway.fallback.openai_api_key.get_secret_value() == "request-openai-key"


def _model(result=None, error=None):
    class Fake:
        def invoke(self, messages, **kwargs):
            if error:
                raise error
            return result
    return Fake()


def test_fallback_after_timeout_and_records_reason():
    captured = []
    gateway = FallbackChatModel(
        primary=_model(error=TimeoutError("network timeout")),
        fallback=_model(AIMessage(content="fallback")),
        primary_name="evon", fallback_name="openai", primary_model="evon", fallback_model="gpt-4o-mini",
        metadata_sink=captured.append,
    )
    result = gateway.invoke("question")
    assert result.content == "fallback"
    assert captured[0].fallback_triggered is True
    assert captured[0].fallback_reason == "timeout"


def test_authentication_failure_falls_back_without_retrying():
    captured = []
    gateway = FallbackChatModel(
        primary=_model(error=RuntimeError("401 unauthorized")), fallback=_model(AIMessage(content="wrong")),
        primary_name="evon", fallback_name="openai", primary_model="evon", fallback_model="gpt-4o-mini",
        metadata_sink=captured.append,
    )
    assert gateway.invoke("question").content == "wrong"
    assert captured[0].fallback_reason == "provider_authentication_error"


def test_provider_error_classification_is_safe():
    category, retryable = classify_provider_exception(RuntimeError("token=secret 503"))
    assert category == "provider_server_error"
    assert retryable is True


def test_structured_output_is_supported_by_gateway():
    class Result(BaseModel):
        answer: str

    class StructuredFake:
        def invoke(self, value):
            return Result(answer="ok")

    class Fake:
        def with_structured_output(self, schema, **kwargs):
            return StructuredFake()

        def invoke(self, messages, **kwargs):
            return AIMessage(content="ok")

    gateway = FallbackChatModel(primary=Fake(), primary_name="openai", primary_model="gpt-4o-mini")
    assert gateway.with_structured_output(Result).invoke("question").answer == "ok"


def gateway_for(primary, fallback, **kwargs):
    return FallbackChatModel(
        primary=primary, fallback=fallback, primary_name="evon", fallback_name="openai",
        primary_model="evon-v3.5", fallback_model="gpt-4o-mini", **kwargs,
    )


@pytest.mark.parametrize("error,reason", [
    (ConnectionError("connection"), "connection_failure"),
    (TimeoutError(), "timeout"),
    (RuntimeError("429 rate limit"), "rate_limited"),
    (RuntimeError("500 server error"), "provider_server_error"),
    (None, "invalid_provider_response"),
])
def test_bounded_recovery_preserves_input(monkeypatch, error, reason):
    monkeypatch.setattr("app.services.llm.fallback.time.sleep", lambda _: None)
    seen = []
    class Primary:
        def invoke(self, messages, **kwargs):
            seen.append(messages)
            if error:
                raise error
            return AIMessage(content="  ")
    class Fallback:
        def invoke(self, messages, **kwargs):
            assert all(original is messages for original in seen)
            assert "page 3" in messages[0].content
            return AIMessage(content="Grounded answer")
    metadata = []
    result = gateway_for(Primary(), Fallback(), retries=1, metadata_sink=metadata.append).invoke("Chunk 7, page 3")
    assert result.content == "Grounded answer"
    assert len(seen) == 2
    assert metadata[0].fallback_reason == reason


@pytest.mark.parametrize("content", ["Answer not found in uploaded PDF.", "Grounded answer"])
def test_valid_results_do_not_trigger_fallback(content):
    assert gateway_for(_model(AIMessage(content=content)), _model(error=AssertionError())).invoke("question").content == content


_LANGUAGE_SAMPLES = dict(zip(
    "en kn hi ta te ml mr gu bn pa ur".split(),
    ["Supported answer", "ಇದು ಉತ್ತರ", "यह उत्तर है", "இது பதில்", "ఇది సమాధానం", "ഇതാണ് ഉത്തരം",
     "हे उत्तर आहे", "આ જવાબ છે", "এটি উত্তর", "ਇਹ ਜਵਾਬ ਹੈ", "یہ جواب ہے"],
))


@pytest.mark.parametrize("language", sorted(LANGUAGE_CODES))
def test_output_validation_falls_back_in_each_registered_language(language):
    def validate(response):
        if not is_language_supported_text(response.content, language):
            raise LLMProviderError("Wrong language", category="wrong_language", retryable=True)
    gateway = gateway_for(_model(AIMessage(content="123")), _model(AIMessage(content=_LANGUAGE_SAMPLES[language])))
    assert gateway.invoke("same evidence", output_validator=validate).content == _LANGUAGE_SAMPLES[language]


def test_invalid_structured_output_falls_back():
    class Result(BaseModel):
        answer: str
    class Structured:
        def __init__(self, result):
            self.result = result
        def with_structured_output(self, schema, **kwargs):
            return _model(self.result)
    result = Result(answer="valid")
    gateway = gateway_for(Structured({"parsed": None, "parsing_error": ValueError()}), Structured(result))
    assert gateway.with_structured_output(Result).invoke("question") == result


def test_circuit_recovers_and_allows_one_probe():
    circuit = ProviderCircuit(1, 0)
    gateway = gateway_for(_model(error=TimeoutError()), _model(AIMessage(content="fallback")), circuit=circuit)
    assert gateway.invoke("question").content == "fallback"
    barrier = Barrier(5)
    def acquire():
        barrier.wait(timeout=5)
        return circuit.acquire()
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda _: acquire(), range(5)))
    epoch, state = next(result for result in results if result[1] == "half_open")
    assert sum(state == "half_open" for _, state in results) == 1
    circuit.finish(epoch, state, False)
    gateway.primary = _model(AIMessage(content="recovered"))
    assert gateway.invoke("question").content == "recovered"


def test_partial_stream_is_discarded_before_fallback():
    class Partial:
        def stream(self, messages, **kwargs):
            yield AIMessageChunk(content="partial")
            raise ConnectionError("connection")
    token = generation_is_current.set(lambda: True)
    try:
        output = gateway_for(Partial(), _model(AIMessage(content="complete"))).invoke("evidence")
    finally:
        generation_is_current.reset(token)
    assert output.content == "complete"


def test_cancelled_stream_closes_and_never_falls_back():
    closed = []
    current = True
    class Partial:
        def stream(self, messages, **kwargs):
            nonlocal current
            try:
                current = False
                yield AIMessageChunk(content="partial")
            finally:
                closed.append(True)
    token = generation_is_current.set(lambda: current)
    try:
        with pytest.raises(CancelledError):
            gateway_for(Partial(), _model(error=AssertionError())).invoke("evidence")
    finally:
        generation_is_current.reset(token)
    assert closed == [True]


def test_safety_refusal_does_not_call_fallback():
    seen = []
    class Fallback:
        def invoke(self, *args, **kwargs):
            seen.append(True)
    refusal = AIMessage(content="", response_metadata={"finish_reason": "content_filter"})
    with pytest.raises(LLMProviderError) as exc:
        gateway_for(_model(refusal), Fallback()).invoke("evidence")
    assert exc.value.category == "safety_refusal"
    assert seen == []


def test_two_failures_return_localized_service_error(monkeypatch):
    from app.api.routes import query
    from app.main import app
    from app.models.auth_models import User
    from app.services.language_registry import generation_unavailable
    from app.services.security.auth_dependencies import get_current_user

    gateway = gateway_for(_model(error=ConnectionError()), _model(error=TimeoutError()))

    def run(*args, **kwargs):
        try:
            gateway.invoke("question")
        except LLMProviderError as exc:
            exc.response_language = "kn"
            raise

    monkeypatch.setattr(query, "run_document_query", run)
    monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: User(id=100000))
    response = TestClient(app).post("/api/ask", json={"question": "What is stated?", "response_language": "kn"})
    assert response.status_code == 503
    assert response.json()["detail"]["message"] == generation_unavailable("kn")


@pytest.mark.parametrize("operation", ["summary", "topics", "questions"])
@pytest.mark.parametrize("primary_fails", [False, True])
def test_document_intelligence_provider_switch(monkeypatch, operation, primary_fails):
    from app.services import document_intelligence_service as intelligence
    monkeypatch.setattr(intelligence, "verify_panel", lambda *args: None)

    text = "ಈ ದಾಖಲೆ ಮುಖ್ಯ ಪ್ರಕ್ರಿಯೆಯನ್ನು ವಿವರಿಸುತ್ತದೆ."
    evidence = [{"chunk_id": 7}]
    payload = {
        "short_summary": text, "detailed_summary": text, "evidence": evidence,
        "topics": [{"title": text, "explanation": text, "evidence": evidence}],
        "main_conclusions": [{"text": text, "evidence": evidence}],
        "questions": [{"question": text, "evidence": evidence, "answerable": True, "source_quote": "Original PDF evidence concerning public services."}],
        "unsupported_items": [],
    }
    active = {"active_doc_id": "doc", "active_filename": "sample.pdf", "evidence_language": "ta"}
    chunks = [{"chunk_id": 7, "page_number": 3, "text": "Original PDF evidence concerning public services."}]
    monkeypatch.setattr(intelligence, "_base", lambda *args: (active, chunks, "kn"))
    seen = []

    class Provider:
        def __init__(self, name):
            self.name = name
        def invoke(self, messages, **kwargs):
            seen.append((self.name, messages))
            assert "CHUNK_ID=7 PAGE=3" in messages[0].content
            assert "Kannada" in messages[0].content
            if primary_fails and self.name == "evon":
                return AIMessage(content="malformed JSON")
            return AIMessage(content=json.dumps(payload, ensure_ascii=False))

    gateway = gateway_for(Provider("evon"), Provider("openai"))
    monkeypatch.setattr(intelligence, "get_llm", lambda _: gateway)
    result = getattr(intelligence, f"generate_document_{operation}")(1, "key", response_language="kn")
    assert result["response_language"] == "kn"
    assert [name for name, _ in seen] == (["evon", "openai"] if primary_fails else ["evon"])
    if primary_fails:
        assert seen[0][1] == seen[1][1]


def test_retrieval_translation_uses_gateway(monkeypatch):
    from app.services import rag_orchestration_service as rag
    translated = "ಈ ದಾಖಲೆ ಏನು ಹೇಳುತ್ತದೆ?"
    model = gateway_for(_model(error=TimeoutError()), _model(AIMessage(content=translated)))
    monkeypatch.setattr(rag, "get_llm", lambda _: model)
    assert rag._translate_query_for_retrieval("What does the document say?", "kn", "key") == translated
