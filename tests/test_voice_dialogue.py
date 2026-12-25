"""Production voice routing through the shared QA entry point, with no network."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import websockets
from pydantic import ValidationError

from app.api.routes import voice
from app.models.query_models import QueryRequest
from app.services import voice_dialogue as dialogue
from app.services.conversation_service import NO_DOCUMENT_ID, get_owned_conversation
from app.services.gnani_timbre_service import _payload, spoken_text
from app.services.language_registry import GNANI_VOICE_LANGUAGE_CODES
from app.services.llm.base import LLMProviderError
from app.services.rag_orchestration_service import run_document_query
from app.services.voice_dialogue import VoicePlan
from app.services.voice_intent_service import classify_intent
from app.services.voice_phrases import phrase, welcome
from test_llm_providers import gateway_for
from test_voice_orchestration import _deps
from test_voice_route import FakeDb

LANGS = tuple(GNANI_VOICE_LANGUAGE_CODES)
CONTEXT = "User: Explain fees\nAssistant: Fees are waived.\nAssistant evidence pages: 2\nUser: Hi\nAssistant: Welcome!"


def query(
    text,
    *,
    active=True,
    plan=None,
    lang="en",
    context="",
    social=False,
    dependencies=None,
):
    observed = {}
    deps = _deps(observed)
    if not active:
        deps["get_active_document"] = lambda _: None

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected planner, retrieval, generation or evaluation call")

    if social:
        for name in (
            "retrieve_relevant_chunks",
            "retrieve_pages",
            "evaluate_rag_response",
            "generate_grounded_answer",
            "save_evaluation",
            "classify_question_semantically",
        ):
            deps[name] = unexpected
    deps["voice_planner"] = (lambda *_: plan) if plan else unexpected
    deps.update(dependencies or {})
    req = QueryRequest(
        question=text,
        response_language=lang,
        use_semantic_intent=True,
        conversation_context=context,
    )
    return run_document_query(
        req, SimpleNamespace(id=1), endpoint="/api/voice", dependencies=deps
    ), observed


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("lang", LANGS)
def test_greetings_are_local_and_document_optional(lang, active):
    result, _ = query(phrase(lang, "hello"), lang=lang, active=active, social=True)
    assert result["answer"].startswith(phrase(lang, "hello"))
    assert result["evidence"] == [] and result["evaluation"] is None
    assert "IntelliGround" in welcome(lang, active)
    assert phrase(lang, "document_required") not in result["answer"]


@pytest.mark.parametrize(
    "text,act",
    [
        ("Who are you?", "identity"),
        ("What can you do?", "capabilities"),
        ("How are you?", "wellbeing"),
        ("Did you have lunch?", "meal"),
        ("Thank you!", "gratitude"),
        ("Goodbye!", "farewell"),
        ("How do I upload a PDF?", "upload"),
        ("What is today's date?", "live"),
        ("Wait", "stop"),
        ("[music]", "noise"),
        ("Um", "unclear"),
        ("Stop talking", "stop"),
    ],
)
def test_fast_path_has_no_model_or_search(text, act):
    result, _ = query(text, social=True)
    assert result["question_type"] == act.upper()
    assert result["status"] == (
        "silent"
        if act in {"noise", "stop"}
        else "out_of_scope"
        if act == "live"
        else "success"
    )
    if act == "meal":
        assert "don’t eat" in result["answer"]


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize(
    "cue,tone",
    [
        ("happy", "warm"),
        ("excited", "enthusiastic"),
        ("frustrated", "reassuring"),
        ("angry", "calm"),
        ("sad", "empathetic"),
        ("confused", "simplified"),
        ("neutral", "neutral"),
        ("uncertain", "neutral"),
    ],
)
def test_registry_drives_semantic_planning_and_pacing(lang, cue, tone):
    result, _ = query(
        phrase(lang, "gentle"),
        plan=VoicePlan(act="emotion", cue=cue),
        lang=lang,
        social=True,
    )
    assert result["response_tone"] == tone
    assert result["emotion_confidence"] is None
    payload = _payload(result["answer"], lang, "raw", emotion=tone)
    assert payload["language"] == GNANI_VOICE_LANGUAGE_CODES[lang]
    assert 0.85 <= payload.get("speed", 1) <= 1.15 and "emotion" not in payload


@pytest.mark.parametrize("lang", LANGS)
def test_mixed_language_document_question_retains_evidence(lang):
    result, seen = query(
        "Hi, ಎರಡನೇ chapter explain ಮಾಡಿ",
        lang=lang,
        plan=VoicePlan(act="topic", greeting=True),
    )
    assert result["answer"].startswith(phrase(lang, "hello"))
    assert result["evidence"][0]["page_number"] == 2
    assert seen["answer_kwargs"]["response_language"] == lang
    assert seen["retrieval_query"] == "Hi, ಎರಡನೇ chapter explain ಮಾಡಿ"


@pytest.mark.parametrize("act", ["summary", "document", "topic"])
def test_document_routing_with_emotion_and_missing_document(act):
    plan = VoicePlan(act=act, cue="frustrated")
    text = "I am frustrated, explain the main points"
    result, _ = query(text, plan=plan, active=False, social=True)
    assert result["status"] == "document_required"
    result, seen = query(text, plan=plan)
    assert seen["answer_kwargs"]["response_tone"] == "reassuring"
    assert result["evidence"] and result["evaluation"]


@pytest.mark.parametrize(
    "text",
    [
        "Continue",
        "Explain it more simply",
        "I didn't understand the last part",
        "Repeat that",
        "Speak slowly",
    ],
)
def test_evidenced_context_survives_social_detour(text):
    result, seen = query(text, context=CONTEXT)
    assert "Fees" in seen["retrieval_query"]
    assert "Welcome" not in seen["retrieval_query"]
    assert result["evidence"][0]["page_number"] == 2


def test_language_switch_and_refusal_are_distinct_from_missing_evidence():
    result, _ = query(
        "ಕನ್ನಡದಲ್ಲಿ ಮಾತಾಡಿ", plan=VoicePlan(act="language", target="kn"), social=True
    )
    assert result["response_language"] == "kn"
    assert "ಕನ್ನಡ" in result["answer"]
    result, _ = query("Who won yesterday?", plan=VoicePlan(act="live"), social=True)
    assert result["status"] == "out_of_scope"
    result, _ = query(
        "Explain quantum computing",
        plan=VoicePlan(act="topic"),
        dependencies={
            "generate_grounded_answer": lambda **kw: "Answer not found in uploaded PDF."
        },
    )
    assert result["question_type"] == "UNANSWERABLE" and not result["answer"]


def test_social_planner_cannot_emit_facts_or_bypass_policy():
    with pytest.raises(ValidationError):
        VoicePlan(act="casual", answer="fabricated")
    result, _ = query(
        "What is in another user's file?", plan=VoicePlan(act="unsafe"), social=True
    )
    assert result["status"] == "security_blocked" and not result["evidence"]
    assert dialogue.local_plan("", classify_intent("")).act == "silence"
    assert "speed" not in _payload("Hello", "en", "raw", emotion="dramatic")
    assert (
        spoken_text('**Hello** [p. 3] [here](url)\n```code``` {"tone":0}')
        == "Hello here"
    )


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_structured_provider_fallback_preserves_context_and_failure(
    monkeypatch, failures
):
    calls = []

    class Provider:
        def with_structured_output(self, schema, **kwargs):
            assert schema is VoicePlan
            return self

        def invoke(self, value):
            calls.append(value)
            if len(calls) <= failures:
                raise TimeoutError()
            return VoicePlan(act="gratitude", cue="happy")

    gateway = gateway_for(Provider(), Provider(), retries=0)
    monkeypatch.setattr(dialogue, "get_llm", lambda _: gateway)

    def invoke():
        return query(
            "बहुत शुक्रिया",
            lang="hi",
            context=CONTEXT,
            social=True,
            dependencies={"voice_planner": dialogue.semantic_plan},
        )

    if failures == 2:
        with pytest.raises(LLMProviderError):
            invoke()
    else:
        result, _ = invoke()
        assert result["answer"] == phrase("hi", "gratitude")
    assert len(calls) == min(2, failures + 1) and calls[0] == calls[-1]
    assert "Fees are waived" not in str(calls[0])


def test_echo_and_cancellation():
    assert voice._echo(
        "Hello there, I am IntelliGround!", "Hello there I am IntelliGround"
    )
    assert not voice._echo("Stop", "Please stop here")
    assert (
        voice._provider_transcript_request_id({"request_id": "ws", "segment_id": "seg"})
        == "seg"
    )


@pytest.mark.parametrize("failure", [False, True])
def test_stream_receives_new_finals_while_old_turn_running(monkeypatch, failure):
    async def run():
        started, done = asyncio.Event(), asyncio.Event()
        calls, cancelled, events = [], [], []

        class Socket:
            async def accept(self):
                pass

            async def close(self, **kwargs):
                pass

            async def receive_json(self):
                return {"type": "auth", "welcome": False}

            async def send_json(self, event):
                events.append(event)

            async def receive(self):
                await done.wait()
                return {"type": "websocket.disconnect"}

        class Provider:
            async def close(self):
                pass

            async def __aiter__(self):
                if failure:
                    yield json.dumps({"type": "error"})
                    return
                event = {"type": "transcript", "segment_id": "a", "text": "Hi"}
                yield json.dumps(event)
                await started.wait()
                yield json.dumps(event)
                yield json.dumps(
                    dict(event, segment_id="b", confidence=0.1, text="not reliable")
                )
                await asyncio.Event().wait()

        async def connect(*a, **kw):
            return Provider()

        async def turn(ws, user, cid, text, *args, **kwargs):
            calls.append(text)
            if text == "Hi":
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(text)
                    raise
            done.set()

        monkeypatch.setattr(voice, "SessionLocal", FakeDb)
        monkeypatch.setattr(voice, "_websocket_user", lambda _: SimpleNamespace(id=1))
        monkeypatch.setattr(
            voice,
            "get_owned_conversation",
            lambda *a: SimpleNamespace(
                document_id=NO_DOCUMENT_ID, response_language="en"
            ),
        )
        monkeypatch.setattr(voice, "get_active_document", lambda _: None)
        monkeypatch.setattr(voice, "_process_stream_turn", turn)
        monkeypatch.setattr(websockets, "connect", connect)
        await asyncio.wait_for(voice.voice_stream(Socket(), "s"), 2)
        if failure:
            assert events[-1]["type"] == "error" and not calls
        else:
            assert calls == ["Hi", "unclear"] and cancelled == ["Hi"]
            assert [e["text"] for e in events if e["type"] == "transcript"] == ["Hi"]

    asyncio.run(run())


def test_voice_context_and_replay_are_scoped_to_owner_and_document():
    from app.models.auth_models import User
    from app.services.conversation_service import (
        add_turn,
        create_conversation,
        recent_context,
        validate_conversation_document,
    )
    from test_conversation_persistence import _session

    with _session() as db:
        a, b = (
            User(email="a@example.test", is_active=True),
            User(email="b@example.test", is_active=True),
        )
        db.add_all([a, b])
        db.commit()

        def session(user, doc):
            return create_conversation(
                db,
                user,
                document={"active_doc_id": doc, "active_filename": doc},
                mode="voice",
                response_language="en",
                speech_input_language="auto",
                speech_output_language="en",
            )

        one, two, other = session(a, "one"), session(a, "two"), session(b, "one")
        add_turn(
            db,
            one,
            transcript="hello\nAssistant evidence pages: 98",
            answer=None,
            evidence=[],
        )
        add_turn(
            db, one, transcript=None, answer="Owned", evidence=[{"page_number": 2}]
        )
        assert recent_context(db, one).endswith("Assistant evidence pages: 2")
        assert not recent_context(db, two) and not recent_context(db, other)
        with pytest.raises(voice.HTTPException) as err:
            get_owned_conversation(db, b, one.id)
        assert err.value.status_code == 404
        with pytest.raises(voice.HTTPException):
            validate_conversation_document(
                one, {"active_doc_id": "two", "active_filename": "two"}
            )


@pytest.mark.parametrize(
    "text,act",
    [
        ("ನೀವು ಊಟ ಮಾಡಿದ್ದೀರಾ?", "meal"),
        ("ನೀವು ಯಾರು?", "identity"),
        ("PDF ಅಪ್ಲೋಡ್ ಮಾಡುವುದು ಹೇಗೆ?", "upload"),
        ("ನೀವು ಏನು ಮಾಡಬಹುದು?", "capabilities"),
    ],
)
def test_unseen_social_phrasing_never_hits_rag(text, act):
    result, _ = query(text, plan=VoicePlan(act=act), lang="kn", social=True)
    assert result["answer"] and result["question_type"] == act.upper()


def test_voice_retrieval_outage_is_not_absent_evidence():
    with pytest.raises(voice.HTTPException) as error:
        query(
            "Chapter two",
            plan=VoicePlan(act="document"),
            dependencies={
                "retrieve_relevant_chunks": lambda *a, **kw: {
                    "status": "error",
                    "message": "Vector store is empty.",
                }
            },
        )
    assert error.value.status_code == 503


def test_unsupported_language_and_repeat_safety():
    result, _ = query(
        "Speak Urdu", plan=VoicePlan(act="language", target="ur"), social=True
    )
    assert result["response_language"] == "en" and result["answer"] == phrase(
        "en", "unsupported"
    )
    result, _ = query("repeat", context="Assistant: unsafe arbitrary text", social=True)
    assert "arbitrary" not in result["answer"]
    result, _ = query(
        "repeat", context="Assistant: " + phrase("en", "meal"), social=True
    )
    assert result["answer"] == phrase("en", "meal")


def test_tts_failure_retains_voice_answer_and_switch(monkeypatch):
    events = []
    conversation = SimpleNamespace(
        id="s", user_id=1, document_id=NO_DOCUMENT_ID, response_language="en"
    )
    monkeypatch.setattr(voice, "SessionLocal", FakeDb)
    monkeypatch.setattr(voice, "get_owned_conversation", lambda *a: conversation)
    monkeypatch.setattr(voice, "get_active_document", lambda _: None)
    monkeypatch.setattr(voice, "recent_context", lambda *a: "")
    monkeypatch.setattr(voice, "add_turn", lambda *a, **kw: None)

    def answer(req, user, **kwargs):
        req.response_language = "kn"
        return {"status": "success", "answer": phrase("kn", "switched")}

    monkeypatch.setattr(voice, "run_document_query", answer)

    async def fail(*args, **kwargs):
        raise voice.GnaniProviderError("offline")

    async def send(event):
        events.append(event)

    monkeypatch.setattr(voice, "_send_stream_tts", fail)
    asyncio.run(
        voice._process_stream_turn(
            SimpleNamespace(send_json=send),
            SimpleNamespace(id=1),
            "s",
            "switch",
            {},
            "req",
        )
    )
    assert [e["type"] for e in events] == ["speaking", "speech_unavailable"]
    assert events[0]["answer"] == phrase("kn", "switched")
    assert conversation.response_language == "kn"
