"""Regression coverage for evidence-grounded semantic construction and rendering."""

import json
from concurrent.futures import CancelledError
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.models.query_models import QueryRequest
from app.services import answer_service, language_recovery_service as recovery
from app.services.language_registry import (
    is_language_supported_text,
    LANGUAGE_CODES,
    shares_script_with_other_language,
)
from app.services.llm.base import LLMProviderError
from app.services.llm.fallback import generation_is_current
from app.services.rag_orchestration_service import run_document_query
from test_intent_orchestration import _dependencies
from test_llm_providers import gateway_for
from test_stage2_languages import Q

ANSWERS = {
    "en": "The workshop starts at 09:17.",
    "mr": "कार्यशाळा सकाळी ०९:१७ वाजता सुरू होते.",
    "hi": "कार्यशाला सुबह 09:17 बजे शुरू होती है।",
    "kn": "ಕಾರ್ಯಾಗಾರ ಬೆಳಿಗ್ಗೆ 09:17ಕ್ಕೆ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ.",
    "ml": "ശില്പശാല 09:17 ന് തുടങ്ങും.",
    "pa": "ਵਰਕਸ਼ਾਪ ਸਵੇਰੇ 09:17 ਵਜੇ ਸ਼ੁਰੂ ਹੁੰਦੀ ਹੈ।",
    "ur": "ورکشاپ صبح 09:17 بجے شروع ہوتی ہے۔",
}
CHUNK = dict(chunk_id=37, page_number=1, text=ANSWERS["en"])


def packet(chunk=CHUNK):
    return json.dumps(
        {
            "claims": [
                {
                    "subject": "The workshop",
                    "relationship": "starts at",
                    "object": "09:17",
                    "qualifications": [],
                    "citations": [
                        {
                            "page_number": chunk["page_number"],
                            "chunk_id": chunk["chunk_id"],
                            "quote": chunk["text"],
                        }
                    ],
                }
            ]
        }
    )


class ScriptedProvider:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.options = []

    def invoke(self, messages, **kwargs):
        self.calls.append(messages)
        self.options.append(kwargs)
        return AIMessage(content=next(self.responses))


@pytest.mark.parametrize(
    "source,target",
    [
        ("mr", "hi"),
        ("hi", "mr"),
        ("mr", "en"),
        ("hi", "kn"),
        ("kn", "hi"),
        ("ml", "pa"),
        ("pa", "hi"),
        ("en", "ur"),
    ],
)
def test_recovery_keeps_original_grounding_and_isolates_target_prompt(
    monkeypatch, source, target
):
    shared = shares_script_with_other_language(source, target)
    chunk = dict(chunk_id=10, page_number=2, text=ANSWERS["en"])
    steps = (
        [packet(chunk), ANSWERS[target]]
        if shared
        else [
            ANSWERS[source],
            packet(chunk),
            ANSWERS[target],
        ]
    )
    provider = ScriptedProvider(steps)
    metadata, reviewed, persisted = [], [], []
    monkeypatch.setattr(
        answer_service,
        "get_llm",
        lambda _: gateway_for(
            provider,
            None,
            metadata_sink=metadata.append,
        ),
    )
    monkeypatch.setattr(
        recovery, "verify_rendering", lambda **data: reviewed.append(data)
    )
    captured = {}
    dependencies = _dependencies(captured)
    retrieve = dependencies["retrieve_relevant_chunks"]

    def real_fixture(query, user_id):
        result = retrieve(query, user_id)
        result["retrieved_chunks"][0]["text"] = chunk["text"]
        return result

    dependencies["retrieve_relevant_chunks"] = real_fixture
    dependencies["generate_grounded_answer"] = answer_service.generate_grounded_answer
    evaluate = dependencies["evaluate_rag_response"]

    def judge(**kwargs):
        result = evaluate(**kwargs)
        result.grounding = 1.0
        return result

    dependencies["evaluate_rag_response"] = judge
    dependencies["save_evaluation"] = lambda result, **kw: persisted.append(result)
    result = run_document_query(
        QueryRequest(question=Q[source], response_language=target),
        SimpleNamespace(id=7),
        dependencies=dependencies,
    )
    assert result["status"] == "success"
    assert result["answer"] == ANSWERS[target]
    assert len(captured["hybrid"]) == 1
    assert result["evidence"][0]["chunk_id"] == 10
    assert result["evidence"][0]["page_number"] == 2
    assert reviewed[0]["question"] == Q[source]
    assert reviewed[0]["evidence"][0]["text"] == chunk["text"]
    assert reviewed[0]["answer"] == captured["evaluation"]["answer"] == ANSWERS[target]
    assert len(persisted) == 1
    assert len(provider.calls) == len(steps)
    plan_index = 0 if shared else 1
    plan = json.loads(provider.calls[plan_index][-1].content)
    assert plan["question"] == Q[source]
    assert plan["original_evidence"] == [chunk]
    assert provider.options[plan_index]["response_format"] == {"type": "json_object"}
    final_payload = json.loads(provider.calls[-1][-1].content)
    assert final_payload == {
        "semantic_claims": [
            {
                "subject": "The workshop",
                "relationship": "starts at",
                "object": "09:17",
                "qualifications": [],
            }
        ]
    }
    assert "response_format" not in provider.options[-1]
    assert metadata[0].language_recovery_attempted and metadata[0].language_corrected
    assert not metadata[0].fallback_triggered
    assert metadata[0].language_recovery_ms >= 0


def test_recovery_fidelity_rejection_uses_provider_fallback(monkeypatch):
    primary = ScriptedProvider([packet(), "कार्यशाला 10:00 बजे शुरू होती है।"])
    fallback = ScriptedProvider([packet(), ANSWERS["hi"]])
    metrics = []
    monkeypatch.setattr(
        answer_service,
        "get_llm",
        lambda _: gateway_for(
            primary,
            fallback,
            retries=1,
            metadata_sink=metrics.append,
        ),
    )

    def review(**kwargs):
        if "10:00" in kwargs["answer"]:
            raise LLMProviderError("Factual drift", category="invalid_grounding")

    monkeypatch.setattr(recovery, "verify_rendering", review)
    evaluated = []
    assert (
        answer_service.generate_grounded_answer(
            Q["mr"],
            [CHUNK],
            "fake",
            response_language="hi",
            grounding_validator=evaluated.append,
        )
        == ANSWERS["hi"]
    )
    assert evaluated == [ANSWERS["hi"]]
    assert len(primary.calls) == len(fallback.calls) == 2
    assert primary.calls[0] == fallback.calls[0]
    assert metrics[0].fallback_triggered and metrics[0].language_corrected


def test_recovery_wrong_language_stops_after_one_attempt_per_provider(monkeypatch):
    primary = ScriptedProvider([packet(), ANSWERS["mr"]])
    fallback = ScriptedProvider([packet(), ANSWERS["mr"]])
    monkeypatch.setattr(
        answer_service, "get_llm", lambda _: gateway_for(primary, fallback, retries=3)
    )
    monkeypatch.setattr(
        recovery,
        "verify_rendering",
        lambda **kw: pytest.fail("wrong language reached judge"),
    )
    with pytest.raises(LLMProviderError) as error:
        answer_service.generate_grounded_answer(
            Q["mr"], [CHUNK], "fake", response_language="hi"
        )
    assert error.value.category == "language_recovery_failed"
    assert len(primary.calls) == len(fallback.calls) == 2


@pytest.mark.parametrize(
    "change",
    [
        "wrong_page",
        "invented_chunk",
        "invented_quote",
        "empty_relation",
        "empty_claims",
    ],
)
def test_semantic_claim_reference_and_relationship_validation(change):
    data = json.loads(packet())
    if change == "empty_claims":
        data["claims"] = []
    elif change == "empty_relation":
        data["claims"][0]["relationship"] = " "
    else:
        ref = data["claims"][0]["citations"][0]
        if change == "wrong_page":
            ref["page_number"] = 99
        elif change == "invented_chunk":
            ref["chunk_id"] = 999
        else:
            ref["quote"] = "The workshop starts at 10:00."
    with pytest.raises(LLMProviderError) as error:
        recovery.parse_semantic_answer(AIMessage(content=json.dumps(data)), [CHUNK])
    assert error.value.category == "invalid_grounding"


@pytest.mark.parametrize(
    "field", ["same_meaning", "answers_question", "grounded", "grounding_score"]
)
def test_independent_review_rejects_each_failed_condition(monkeypatch, field):
    values = dict(
        same_meaning=True,
        answers_question=True,
        grounded=True,
        grounding_score=1.0,
        reason="fixture",
    )
    values[field] = 0.0 if field == "grounding_score" else False
    messages = []

    class Judge:
        def with_structured_output(self, schema):
            assert schema is recovery.RenderingReview
            return self

        def invoke(self, data):
            messages.extend(data)
            return recovery.RenderingReview(**values)

    monkeypatch.setattr(recovery, "get_judge_llm", lambda key: Judge())
    with pytest.raises(LLMProviderError) as error:
        recovery.verify_rendering(
            question=Q["mr"],
            semantic_answer=recovery.SemanticAnswer.model_validate_json(packet()),
            answer=ANSWERS["hi"],
            language="hi",
            evidence=[CHUNK],
            api_key="fake",
        )
    assert error.value.category == "invalid_grounding"
    data = json.loads(messages[-1].content)
    assert data["evidence"][0]["chunk_id"] == 37
    assert data["semantic_answer"]["claims"][0]["relationship"] == "starts at"


def test_shared_script_ambiguity_uses_independent_check_before_grounding(monkeypatch):
    ambiguous = "प्रशिक्षण कार्यक्रम 09:17."
    provider = ScriptedProvider([ambiguous, packet(), ANSWERS["hi"]])
    checked = []

    def identify(text, language, key):
        checked.append((text, language))
        raise LLMProviderError("Wrong response language", category="wrong_language")

    monkeypatch.setattr(
        answer_service, "get_llm", lambda _: gateway_for(provider, None)
    )
    monkeypatch.setattr(answer_service, "verify_output_language", identify)
    monkeypatch.setattr(recovery, "verify_rendering", lambda **kw: None)
    evaluated = []
    answer = answer_service.generate_grounded_answer(
        Q["kn"],
        [CHUNK],
        "fake",
        response_language="hi",
        grounding_validator=evaluated.append,
    )
    assert checked == [(ambiguous, "hi")]
    assert evaluated == [answer] == [ANSWERS["hi"]]


def test_content_and_language_reviews_are_independent(monkeypatch):
    requests = []

    class Judge:
        def with_structured_output(self, schema):
            self.schema = schema
            return self

        def invoke(self, messages):
            requests.append((self.schema, json.loads(messages[-1].content)))
            if self.schema is recovery.RenderingReview:
                return recovery.RenderingReview(
                    same_meaning=True,
                    answers_question=True,
                    grounded=True,
                    grounding_score=1.0,
                    reason="Supported",
                )
            return recovery.LanguageIdentityReview(
                matches_requested_language=False, reason="Wrong language"
            )

    monkeypatch.setattr(recovery, "get_judge_llm", lambda key: Judge())
    with pytest.raises(LLMProviderError) as error:
        recovery.verify_rendering(
            question=Q["mr"],
            semantic_answer=recovery.SemanticAnswer.model_validate_json(packet()),
            answer=ANSWERS["hi"],
            language="hi",
            evidence=[CHUNK],
            api_key="fake",
        )
    assert error.value.category == "wrong_language"
    assert requests[0][1]["semantic_answer"]["claims"][0]["object"] == "09:17"
    assert requests[1] == (
        recovery.LanguageIdentityReview,
        {"requested_language": "Hindi", "prose": ANSWERS["hi"]},
    )


def test_cancelled_recovery_review_never_starts_another_judge(monkeypatch):
    current = True
    calls = []

    class Judge:
        def with_structured_output(self, schema):
            calls.append(schema)
            return self

        def invoke(self, messages):
            nonlocal current
            current = False
            return recovery.RenderingReview(
                same_meaning=True,
                answers_question=True,
                grounded=True,
                grounding_score=1.0,
                reason="Supported",
            )

    monkeypatch.setattr(recovery, "get_judge_llm", lambda key: Judge())
    token = generation_is_current.set(lambda: current)
    try:
        with pytest.raises(CancelledError):
            recovery.verify_rendering(
                question=Q["mr"],
                semantic_answer=recovery.SemanticAnswer.model_validate_json(packet()),
                answer=ANSWERS["hi"],
                language="hi",
                evidence=[CHUNK],
                api_key="fake",
            )
    finally:
        generation_is_current.reset(token)
    assert calls == [recovery.RenderingReview]


def test_marathi_inflections_are_rejected_as_hindi():
    from app.services.language_registry import (
        devanagari_language,
        needs_semantic_language_check,
    )

    candidate = "कार्यशाळेसाठी तुम्हाला फोटो ओळखपत्र आणावे लागेल।"
    assert devanagari_language(candidate) == "mr"
    assert not is_language_supported_text(candidate, "hi")
    assert needs_semantic_language_check("कार्यशाळा Room Two में 09:17 पर हो रही है।", "hi")


def test_shared_script_invalid_plan_reconstructs_from_source_without_draft(monkeypatch):
    mixed = "कार्यशाळा Room Two में 09:17 पर हो रही है।"
    provider = ScriptedProvider([mixed, packet(), ANSWERS["hi"]])
    monkeypatch.setattr(
        answer_service, "get_llm", lambda _: gateway_for(provider, None)
    )
    monkeypatch.setattr(recovery, "verify_rendering", lambda **kw: None)
    grounded = []
    output = answer_service.generate_grounded_answer(
        Q["mr"],
        [CHUNK],
        "fake",
        response_language="hi",
        grounding_validator=grounded.append,
    )
    assert output == ANSWERS["hi"]
    assert grounded == [output]
    assert len(provider.calls) == 3
    reconstruction = json.loads(provider.calls[1][-1].content)
    assert reconstruction["original_evidence"] == [CHUNK]
    assert mixed not in provider.calls[1][-1].content


def test_normal_valid_response_does_not_construct_semantic_plan(monkeypatch):
    provider = ScriptedProvider([ANSWERS["kn"]])
    monkeypatch.setattr(
        answer_service, "get_llm", lambda _: gateway_for(provider, None)
    )
    monkeypatch.setattr(
        recovery, "verify_rendering", lambda **kw: pytest.fail("unnecessary recovery")
    )
    assert (
        answer_service.generate_grounded_answer(
            Q["hi"],
            [CHUNK],
            "fake",
            response_language="kn",
        )
        == ANSWERS["kn"]
    )
    assert len(provider.calls) == 1


def test_location_and_negation_are_explicit_in_semantic_renderer(monkeypatch):
    source = dict(
        chunk_id=8,
        page_number=3,
        text="The workshop is in Room Two. Guests must not bring cameras.",
    )
    claims = {
        "claims": [
            {
                "subject": "The workshop",
                "relationship": "is held in",
                "object": "Room Two",
                "qualifications": [],
                "citations": [
                    {
                        "chunk_id": 8,
                        "page_number": 3,
                        "quote": "The workshop is in Room Two.",
                    }
                ],
            },
            {
                "subject": "Guests",
                "relationship": "must not bring",
                "object": "cameras",
                "qualifications": [],
                "citations": [
                    {
                        "chunk_id": 8,
                        "page_number": 3,
                        "quote": "Guests must not bring cameras.",
                    }
                ],
            },
        ]
    }
    provider = ScriptedProvider(
        [json.dumps(claims), "कार्यशाला कक्ष दो में है। मेहमान कैमरे नहीं ला सकते।"]
    )
    monkeypatch.setattr(
        answer_service, "get_llm", lambda _: gateway_for(provider, None)
    )
    reviewed = []
    monkeypatch.setattr(recovery, "verify_rendering", lambda **kw: reviewed.append(kw))
    answer_service.generate_grounded_answer(
        "कार्यशाळा कुठे आहे आणि काय आणू नये?",
        [source],
        "fake",
        response_language="hi",
        query_language="mr",
    )
    facts = json.loads(provider.calls[-1][-1].content)["semantic_claims"]
    assert [(fact["relationship"], fact["object"]) for fact in facts] == [
        ("is held in", "Room Two"),
        ("must not bring", "cameras"),
    ]
    assert reviewed[0]["semantic_answer"].claims[0].citations[0].chunk_id == 8


@pytest.mark.parametrize("language", sorted(LANGUAGE_CODES))
def test_exhausted_recovery_returns_localized_generation_failure(language):
    import asyncio
    from app.main import generation_error_handler
    from app.services.language_registry import failure_message

    error = LLMProviderError("Recovery exhausted", category="language_recovery_failed")
    error.response_language = language
    response = asyncio.run(generation_error_handler(None, error))
    detail = json.loads(response.body)["detail"]
    assert response.status_code == 503
    assert detail["code"] == "LANGUAGE_RECOVERY_FAILED"
    assert detail["message"] == failure_message(language, "wrong_language")
