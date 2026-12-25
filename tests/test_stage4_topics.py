"""Topic selection preserves server-authorized provenance across output languages."""

import json
from types import SimpleNamespace

import pytest
from app.services import (
    document_intelligence_service as intelligence,
    retrieval_service as retrieval,
)
from app.services.question_provenance import resolve_saved_question
from app.models.document_intelligence_models import DocumentTopicsResponse
from app.models.query_models import QueryRequest
from app.services.rag_orchestration_service import run_document_query
from test_intent_orchestration import _dependencies
from test_stage2_languages import DOC, Q


@pytest.mark.parametrize("language", sorted(Q))
def test_topic_provenance_survives_panel_and_language_switch(monkeypatch, language):
    chunk = dict(
        chunk_id=37,
        page_number=9,
        text="The workshop starts at 09:17. All participants should register at the reception desk before the morning training session and bring their photo identification.",
        doc_id="doc-1",
        file_name="source.pdf",
    )
    title = Q[language]
    monkeypatch.setattr(
        intelligence, "_base", lambda *a, **kw: (DOC, [chunk], language)
    )
    monkeypatch.setattr(
        intelligence,
        "_invoke",
        lambda *a, **kw: {
            "short_summary": title,
            "detailed_summary": title,
            "topics": [
                dict(
                    title=title,
                    explanation=title,
                    canonical_topic="Workshop start time",
                    evidence=[{"chunk_id": 37}],
                )
            ],
            "main_conclusions": [dict(text=title, evidence=[{"chunk_id": 37}])],
            "unsupported_items": [],
        },
    )
    panel = DocumentTopicsResponse.model_validate(
        intelligence.generate_document_topics(7, "fake", language)
    )
    item = panel.topics[0].model_dump()
    conversation = SimpleNamespace(
        document_id="doc-1",
        document_sha256="version1",
        topics_json=panel.model_dump_json(),
        questions_json=None,
    )
    saved = resolve_saved_question(
        {"question_id": item["topic_id"]}, title, conversation, DOC
    )
    assert saved and saved["topic_id"] == item["topic_id"]
    assert (
        resolve_saved_question(
            {"question_id": item["topic_id"]}, title + " edited", conversation, DOC
        )
        is None
    )
    monkeypatch.setattr(
        retrieval,
        "load_sparse_vectorstore",
        lambda *a, **kw: SimpleNamespace(
            records=[SimpleNamespace(metadata=chunk, text=chunk["text"])]
        ),
    )
    req = QueryRequest(question=title, response_language="kn")
    req._saved_question = saved
    captured = {}
    deps = _dependencies(captured)
    deps["get_active_document"] = lambda _: DOC
    answer = run_document_query(req, SimpleNamespace(id=7), dependencies=deps)
    assert answer["suggestion_status"] == "verified"
    assert answer["evidence"][0]["page_number"] == 9
    assert captured["answer"]["response_language"] == "kn"
    assert (
        captured["answer"]["question"]
        == "Explain the following document topic: Workshop start time"
    )


def test_panel_review_rejects_unanswerable_candidate(monkeypatch):
    from app.services.evaluation import document_panel_judge as judge
    from app.services.llm.base import LLMProviderError

    class Reviewer:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return judge.DocumentPanelReview(
                grounded=True,
                answerable=False,
                language_correct=True,
                semantic_identity_preserved=True,
                reason="Unsupported question",
            )

    monkeypatch.setattr(judge, "get_judge_llm", lambda _: Reviewer())
    with pytest.raises(LLMProviderError) as error:
        judge.verify_panel(
            {"questions": [{"question": "Unanswerable?"}]},
            [dict(chunk_id=37, page_number=1, text="Source")],
            "en",
            "fake",
        )
    assert error.value.category == "invalid_grounding"


def test_bounded_panel_rendering_keeps_original_citation(monkeypatch):
    from langchain_core.messages import AIMessage
    from test_llm_providers import gateway_for

    chunk = dict(
        chunk_id=37,
        page_number=9,
        text="The workshop starts at 09:17. All attendees must bring photo identification.",
        doc_id="doc-1",
        file_name="source.pdf",
    )
    text = "The workshop starts at 09:17."
    neutral = {
        "short_summary": text,
        "detailed_summary": text,
        "topics": [
            {
                "title": "Workshop timing",
                "canonical_topic": "Workshop timing",
                "explanation": text,
                "evidence": [{"chunk_id": 37}],
            }
        ],
        "main_conclusions": [],
        "unsupported_items": [],
    }
    hindi = "कार्यशाला 09:17 बजे शुरू होती है।"
    localized = {
        "short_summary": hindi,
        "detailed_summary": hindi,
        "topics.0.title": "कार्यशाला का समय",
        "topics.0.explanation": hindi,
    }
    responses = iter([neutral, neutral, localized])
    calls = []

    class Provider:
        def invoke(self, messages, **kwargs):
            calls.append(messages)
            return AIMessage(content=json.dumps(next(responses), ensure_ascii=False))

    monkeypatch.setattr(intelligence, "_base", lambda *a, **kw: (DOC, [chunk], "hi"))
    monkeypatch.setattr(
        intelligence, "get_llm", lambda _: gateway_for(Provider(), None)
    )
    reviewed = []
    monkeypatch.setattr(
        intelligence, "verify_panel", lambda *args: reviewed.append(args)
    )
    result = intelligence.generate_document_summary(7, "fake", "hi")
    assert len(calls) == 3
    assert result["short_summary"] == hindi
    assert result["topics"][0]["supporting_chunk_ids"] == [37]
    assert result["topics"][0]["canonical_question"] == "Workshop timing"
    assert reviewed[0][0]["topics"][0]["evidence"] == [{"chunk_id": 37}]


def test_document_wide_sampling_keeps_first_middle_and_last_pages(monkeypatch):
    records = [
        SimpleNamespace(
            metadata=dict(
                doc_id="doc-1", file_name="source.pdf", page_number=i, chunk_id=i
            ),
            text=f"Document evidence page {i}.",
        )
        for i in reversed(range(1, 61))
    ]
    monkeypatch.setattr(intelligence, "get_active_document", lambda _: DOC)
    monkeypatch.setattr(
        intelligence, "load_sparse_index", lambda _: SimpleNamespace(records=records)
    )
    _, chunks = intelligence._load_evidence(7, limit=24)
    pages = [chunk["page_number"] for chunk in chunks]
    assert len(pages) == 24 and pages[0] == 1 and pages[-1] == 60
    assert any(26 <= page <= 34 for page in pages)
