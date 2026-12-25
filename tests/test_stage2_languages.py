"""Stage 2 request contracts. No external credentials, indexes or databases."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.api.routes import query, voice
from app.models.query_models import QueryRequest
from app.services import (
    rag_orchestration_service as rag,
    retrieval_service as retrieval,
)
from app.services.language_detection_service import detect_voice_language
from app.services.language_registry import GNANI_VOICE_LANGUAGE_CODES, LANGUAGE_CODES
from test_intent_orchestration import _dependencies
from test_voice_route import FakeDb

Q = {
    "en": "When does the workshop start?",
    "kn": "ಕಾರ್ಯಾಗಾರ ಯಾವಾಗ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ?",
    "ml": "ശില്പശാല എപ്പോൾ തുടങ്ങും?",
    "hi": "कार्यशाला कब शुरू होती है?",
    "pa": "ਵਰਕਸ਼ਾਪ ਕਦੋਂ ਸ਼ੁਰੂ ਹੁੰਦੀ ਹੈ?",
    "ta": "பயிலரங்கு எப்போது தொடங்கும்?",
    "te": "కార్యశాల ఎప్పుడు ప్రారంభమవుతుంది?",
    "mr": "कार्यशाळा कधी सुरू होते?",
    "gu": "કાર્યશાળા ક્યારે શરૂ થાય છે?",
    "bn": "কর্মশালা কখন শুরু হবে?",
    "ur": "ورکشاپ کب شروع ہوگی؟",
}
DOC = {
    "active_doc_id": "doc-1",
    "active_filename": "source.pdf",
    "sha256": "version1",
    "evidence_language": "en",
}
FACT = "The workshop starts at 09:17. All participants should register at the reception desk before the morning training session."
USER = SimpleNamespace(id=7)


def test_malayalam_selection_punjabi_answer_recovers_source(monkeypatch):
    from app.services import document_intelligence_service as intelligence

    chunk = dict(
        chunk_id=37, page_number=9, text=FACT, doc_id="doc-1", file_name="source.pdf"
    )
    monkeypatch.setattr(intelligence, "_base", lambda *a, **kw: (DOC, [chunk], "ml"))
    monkeypatch.setattr(
        intelligence,
        "_invoke",
        lambda *a, **kw: {
            "questions": [
                dict(
                    question=Q["ml"],
                    canonical_question=Q["en"],
                    answerable=True,
                    source_quote=FACT,
                    evidence=[{"chunk_id": 37}],
                )
            ]
        },
    )
    items = intelligence.generate_document_questions(7, "fake", "ml")
    suggestion = items["questions"][0]
    conversation = SimpleNamespace(
        id="c",
        document_id="doc-1",
        document_name="source.pdf",
        questions_json=json.dumps(items),
        response_language="ml",
        document_sha256="version1",
    )
    monkeypatch.setattr(query, "get_owned_conversation", lambda *a: conversation)
    monkeypatch.setattr(query, "get_active_document", lambda _: DOC)
    monkeypatch.setattr(query, "document_artifacts_available", lambda *a: (True, ""))
    monkeypatch.setattr(query, "recent_context", lambda *a: "")
    monkeypatch.setattr(query, "add_turn_if_new", lambda *a, **kw: None)
    monkeypatch.setattr(rag, "_translate_query_for_retrieval", lambda *a: Q["en"])
    record = SimpleNamespace(metadata=chunk, text=FACT)
    monkeypatch.setattr(
        retrieval,
        "load_sparse_vectorstore",
        lambda *a, **kw: SimpleNamespace(records=[record]),
    )
    captured = {}
    deps = _dependencies(captured)
    deps["get_active_document"] = lambda _: DOC

    def answer(**kw):
        captured["answer"] = kw
        if any(c["text"] == FACT for c in kw["retrieved_chunks"]):
            return "ਵਰਕਸ਼ਾਪ 09:17 ਵਜੇ ਸ਼ੁਰੂ ਹੁੰਦੀ ਹੈ।"
        return "Answer not found in uploaded PDF."

    deps["generate_grounded_answer"] = answer
    monkeypatch.setattr(
        query,
        "run_document_query",
        lambda req, user, **kw: rag.run_document_query(req, user, dependencies=deps),
    )
    request = QueryRequest(
        question=Q["ml"],
        response_language="pa",
        conversation_id="c",
        suggestion_provenance=suggestion,
    )
    result = query.ask_question(
        request, USER, SimpleNamespace(add=lambda _: None, commit=lambda: None)
    )
    assert result["status"] == "success"
    assert result["evidence"][0]["page_number"] == 9
    assert result["response_language"] == "pa" and "09:17" in result["answer"]
    assert captured["answer"]["original_question"] == Q["ml"]
    assert suggestion["question_id"] and suggestion["canonical_question"] == Q["en"]


@pytest.mark.parametrize("language", GNANI_VOICE_LANGUAGE_CODES)
def test_spoken_language_controls_generation_and_tts(monkeypatch, language):
    conversation = SimpleNamespace(
        id="c",
        document_id="doc-1",
        document_name="source.pdf",
        response_language="pa",
        speech_input_language="auto",
    )
    monkeypatch.setattr(voice, "get_owned_conversation", lambda *a: conversation)
    monkeypatch.setattr(voice, "get_active_document", lambda _: DOC)
    monkeypatch.setattr(voice, "SessionLocal", FakeDb)
    monkeypatch.setattr(voice, "recent_context", lambda *a: "")
    monkeypatch.setattr(voice, "add_turn", lambda *a, **k: None)
    seen = []

    def generate(request, *a, **kw):
        seen.append((request.query_language, request.response_language))
        return {"status": "success", "answer": Q[language], "evidence": []}

    async def speak(ws, text, **kwargs):
        seen.append(kwargs["language"])

    async def send(event):
        pass

    monkeypatch.setattr(voice, "run_document_query", generate)
    monkeypatch.setattr(voice, "_send_stream_tts", speak)
    asyncio.run(
        voice._process_stream_turn(
            SimpleNamespace(send_json=send),
            USER,
            "c",
            Q[language],
            {},
            "req",
            provider_language=language,
        )
    )
    assert seen == [(language, language), language]


@pytest.mark.parametrize("text", ["OK", "yes", "hmm"])
def test_ambiguous_speech_keeps_last_language(text):
    assert detect_voice_language(text, "kn", "en-IN")["language"] == "kn"


@pytest.mark.parametrize("source", sorted(LANGUAGE_CODES))
@pytest.mark.parametrize("output", sorted(LANGUAGE_CODES))
def test_manual_language_matrix(source, output):
    captured = {}
    result = rag.run_document_query(
        QueryRequest(question=Q[source], response_language=output),
        USER,
        dependencies=_dependencies(captured),
    )
    assert result["status"] == "success"
    assert captured["answer"]["original_question"] == Q[source]
    assert captured["answer"]["response_language"] == output
    assert result["query_language"] == source
    assert result["evidence"][0]["page_number"] == 2


@pytest.mark.parametrize("source", sorted(LANGUAGE_CODES))
@pytest.mark.parametrize("output", sorted(LANGUAGE_CODES))
def test_restored_selection_matrix(monkeypatch, source, output):
    from app.services.question_provenance import metadata, resolve_saved_question

    chunk = dict(
        chunk_id=37, page_number=9, text=FACT, doc_id="doc-1", file_name="source.pdf"
    )
    record = SimpleNamespace(metadata=chunk, text=FACT)
    monkeypatch.setattr(
        retrieval,
        "load_sparse_vectorstore",
        lambda *a, **kw: SimpleNamespace(records=[record]),
    )
    item = dict(
        metadata(DOC, Q[source], Q["en"], source, [chunk]),
        question=Q[source],
        document_id="doc-1",
        supporting_chunk_ids=[37],
        answerability="validated",
    )
    conversation = SimpleNamespace(
        document_id="doc-1",
        document_sha256="version1",
        questions_json=json.dumps({"questions": [item]}),
    )
    request = QueryRequest(question=Q[source], response_language=output)
    request._saved_question = resolve_saved_question(
        {"question_id": item["question_id"], "supporting_chunk_ids": [999]},
        Q[source],
        conversation,
        DOC,
    )
    captured = {}
    deps = _dependencies(captured)
    deps["get_active_document"] = lambda uid: DOC
    result = rag.run_document_query(request, USER, dependencies=deps)
    assert result["suggestion_status"] == "verified"
    assert captured["answer"]["original_question"] == Q[source]
    assert captured["answer"]["response_language"] == output
    assert (
        result["evidence"][0]["chunk_id"] == 37
        and result["evidence"][0]["page_number"] == 9
    )
    assert len(captured["hybrid"]) == 1


def test_reject_stale_edited_and_cross_document_selection(monkeypatch):
    from app.services.question_provenance import metadata, resolve_saved_question

    chunk = dict(
        chunk_id=37, page_number=9, text=FACT, doc_id="doc-1", file_name="source.pdf"
    )
    item = dict(
        metadata(DOC, Q["ml"], Q["en"], "ml", [chunk]),
        question=Q["ml"],
        document_id="doc-1",
        supporting_chunk_ids=[37],
        answerability="validated",
    )
    conversation = SimpleNamespace(
        document_id="doc-1",
        document_sha256="version1",
        questions_json=json.dumps({"questions": [item]}),
    )
    assert not resolve_saved_question(item, "edited", conversation, DOC)
    assert not resolve_saved_question(
        item, Q["ml"], conversation, dict(DOC, sha256="new")
    )
    assert not resolve_saved_question(
        item, Q["ml"], conversation, dict(DOC, active_doc_id="other")
    )
    record = SimpleNamespace(metadata=chunk, text="Different evidence")
    monkeypatch.setattr(
        retrieval,
        "load_sparse_vectorstore",
        lambda *a, **kw: SimpleNamespace(records=[record]),
    )
    assert not retrieval.suggestion_evidence(7, DOC, item)


def test_correct_once_without_retrieval_or_grounding_bypass(monkeypatch):
    from app.services import answer_service
    from langchain_core.messages import AIMessage
    from test_llm_providers import gateway_for

    calls = []
    reviewed = []
    monkeypatch.setattr(
        "app.services.language_recovery_service.verify_rendering",
        lambda **kwargs: reviewed.append(kwargs),
    )

    class Primary:
        def invoke(self, messages, **kw):
            calls.append(messages)
            responses = ["English draft", json.dumps({"claims": [{
                "subject": "Document", "relationship": "contains", "object": "hybrid evidence",
                "qualifications": [], "citations": [{"page_number":2,"chunk_id":10,"quote":"Hybrid evidence"}],
            }]}), "ਦਸਤਾਵੇਜ਼ ਅਧਾਰਿਤ ਜਵਾਬ"]
            return AIMessage(content=responses[len(calls)-1])

    monkeypatch.setattr(
        answer_service, "get_llm", lambda _: gateway_for(Primary(), None)
    )
    captured = {}
    deps = _dependencies(captured)
    deps["generate_grounded_answer"] = answer_service.generate_grounded_answer
    evaluate = deps["evaluate_rag_response"]

    def judge(**kw):
        result = evaluate(**kw)
        result.grounding = 1.0
        return result

    deps["evaluate_rag_response"] = judge
    result = rag.run_document_query(
        QueryRequest(question=Q["kn"], response_language="pa"), USER, dependencies=deps
    )
    assert (
        result["status"] == "success"
        and result["answer"] == captured["evaluation"]["answer"]
    )
    assert len(calls) == 3
    assert json.loads(calls[1][-1].content)["question"] == Q["kn"]
    assert json.loads(calls[1][-1].content)["original_evidence"][0]["text"] == "Hybrid evidence"
    assert Q["kn"] not in calls[2][-1].content
    assert reviewed[0]["semantic_answer"].claims[0].citations[0].chunk_id == 10
    assert reviewed[0]["answer"] == result["answer"]
    assert len(captured["hybrid"]) == 1
    assert result["evidence"][0]["chunk_id"] == 10


def test_language_capabilities_and_mixed_speech():
    from app.services.language_registry import (
        language_capabilities,
        is_language_supported_text,
    )

    for code in LANGUAGE_CODES:
        caps = language_capabilities(code)
        assert caps["text"]
        for key in ("stt", "tts", "auto_detection", "streaming", "catalogue"):
            assert bool(caps[key]) == (code in GNANI_VOICE_LANGUAGE_CODES)
    assert detect_voice_language("PDF " + Q["mr"], "hi")["language"] == "mr"
    assert detect_voice_language("PDF " + Q["hi"], "mr")["language"] == "hi"
    assert not is_language_supported_text("यह उत्तर है।", "mr")
    assert not is_language_supported_text("हे उत्तर आहे.", "hi")
    assert is_language_supported_text("“Training Room Two” येथे कार्यशाळा आहे.", "mr")


def test_cache_isolation_replacement_and_degraded_search(monkeypatch):
    from langchain_core.documents import Document
    from app.services.bm25_service import BM25Index
    from app.services.reranker_service import CrossEncoderReranker

    chunk = Document(
        page_content=FACT,
        metadata=dict(
            doc_id="doc-1", file_name="source.pdf", chunk_id=37, page_number=9
        ),
    )

    class Dense:
        docstore = SimpleNamespace(_dict={1: chunk})
        calls = 0

        def similarity_search_with_score(self, *a):
            self.calls += 1
            return [(chunk, 0.2)]

    dense = Dense()
    sparse = BM25Index.from_documents([chunk])
    active = dict(DOC)
    monkeypatch.setattr(retrieval, "get_active_document", lambda uid: active)
    monkeypatch.setattr(
        retrieval, "get_reranker", lambda: CrossEncoderReranker(enabled=False)
    )
    monkeypatch.setattr(retrieval, "load_vectorstore", lambda *a, **k: dense)
    monkeypatch.setattr(retrieval, "load_sparse_vectorstore", lambda *a, **k: sparse)

    def read(uid):
        return retrieval.retrieve_relevant_chunks(Q["en"], uid)["retrieved_chunks"]

    read(7)[0]["text"] = "mutated"
    assert read(7)[0]["text"] == FACT and dense.calls == 1
    read(8)
    active["sha256"] = "new"
    read(8)
    assert dense.calls == 3
    active["active_doc_id"] = "other"
    assert not read(8)
    active.update(DOC)
    dense = Dense()
    assert read(7) and dense.calls == 1
    dense = Dense()

    def fail(*args):
        raise RuntimeError("offline")

    dense.similarity_search_with_score = fail
    assert read(7)[0]["text"] == FACT


def test_rest_voice_switches_without_selector_and_text_only_urdu(monkeypatch):
    from io import BytesIO
    from fastapi import UploadFile

    convo = SimpleNamespace(
        id="s",
        document_id="doc-1",
        document_name="source.pdf",
        response_language="pa",
        speech_input_language="auto",
        speech_output_language="pa",
    )
    monkeypatch.setattr(voice, "get_owned_conversation", lambda *a: convo)
    monkeypatch.setattr(voice, "get_active_document", lambda uid: DOC)
    monkeypatch.setattr(voice, "recent_context", lambda *a: "")
    monkeypatch.setattr(voice, "add_turn", lambda *a, **kw: None)
    turns = iter(
        [
            ("kn", Q["kn"]),
            ("en", Q["en"]),
            ("hi", Q["hi"]),
            ("mr", Q["mr"]),
            ("en", "yes"),
            ("ur", Q["ur"]),
        ]
    )
    spoken = []

    def transcribe(*args, **kw):
        assert kw["language"] == "auto"
        code, text = next(turns)
        return {"transcript": text, "detected_language_code": code + "-IN"}

    def generate(req, *a, **kwargs):
        return {"status": "success", "answer": Q[req.response_language]}

    def speak(answer, language, **kw):
        spoken.append(language)
        return b"audio", "audio/wav"

    monkeypatch.setattr(voice, "transcribe_audio", transcribe)
    monkeypatch.setattr(voice, "run_document_query", generate)
    monkeypatch.setattr(voice, "synthesize_speech", speak)
    for index, expected in enumerate(["kn", "en", "hi", "mr", "mr", "ur"]):
        result = asyncio.run(
            voice.voice_turn(
                "s",
                audio=UploadFile(BytesIO(b"fixture"), filename="turn.wav"),
                current_user=USER,
                db=FakeDb(),
                response_emotion="AUTO",
                response_length="short",
                access_password="",
                user_openai_api_key="",
            )
        )
        assert result["voice_response_language"] == expected
        if index == 4:
            assert (
                result["voice_input_language"] is None
                and result["language_status"] == "uncertain"
            )
    assert spoken == ["kn", "en", "hi", "mr", "mr"]
    assert (
        result["failure_code"] == "unsupported_voice_language"
        and result["answer"] == Q["ur"]
    )
    assert detect_voice_language("你好", "kn")["language"] == "und"


def test_qa_translation_cache_scope_and_no_cached_errors(monkeypatch):
    calls = []

    def translate(*args):
        calls.append(True)
        return None if len(calls) == 1 else Q["en"]

    monkeypatch.setattr(rag, "_translate_query_for_retrieval", translate)
    for uid, doc in [
        (7, DOC),
        (7, DOC),
        (7, DOC),
        (8, DOC),
        (7, dict(DOC, sha256="new")),
    ]:
        rag._retrieval_copy("test copy", "en", "", uid, doc)
    assert len(calls) == 4


def test_page_and_chunk_must_be_a_matching_pair():
    from app.services.evaluation.citation_evaluator import evaluate_citation_quality

    chunks = [dict(chunk_id=1, page_number=1), dict(chunk_id=2, page_number=2)]
    assert evaluate_citation_quality(chunks, [dict(chunk_id=2, page_number=1)]) == 0


def test_foreign_panel_rejected_before_generation(monkeypatch):
    from fastapi import HTTPException
    from app.api.routes import document_intelligence as route
    from app.models.document_intelligence_models import DocumentLanguageRequest

    monkeypatch.setattr(route, "get_active_document", lambda uid: DOC)
    monkeypatch.setattr(
        route,
        "get_owned_conversation",
        lambda *args: SimpleNamespace(document_id="other", document_name="source.pdf"),
    )
    monkeypatch.setattr(route, "_api_key", lambda *args: pytest.fail("unexpected generation"))
    request = DocumentLanguageRequest(
        document_id="doc-1", conversation_id="c", response_language="ml"
    )
    with pytest.raises(HTTPException) as error:
        route.document_summary(request, USER, FakeDb())
    assert error.value.status_code == 409
