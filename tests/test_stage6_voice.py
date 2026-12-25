"""Voice acceptance regressions using the existing semantic planner seams."""
import pytest
from types import SimpleNamespace

from app.models.query_models import QueryRequest
from app.services.voice_dialogue import VoicePlan, plan_turn
from app.services.voice_intent_service import classify_intent
from app.services.voice_phrases import phrase
from app.services.language_registry import GNANI_VOICE_LANGUAGE_CODES
from app.services.language_detection_service import detect_voice_language
from app.services.voice_document_state import voice_document_state
from app.api.routes.voice import _voice_output
from test_voice_dialogue import query


@pytest.mark.parametrize("lang", GNANI_VOICE_LANGUAGE_CODES)
@pytest.mark.parametrize("ready", [True, False])
def test_compound_social_intent_preserves_all_requests(lang, ready):
    plan = VoicePlan(act="audio_check", greeting=True, hearing_check=True, wellbeing_check=True)
    result,_ = query("Hey, hello! How are you? Can you hear me?", plan=plan, active=ready, lang=lang, social=True)
    assert phrase(lang, "audio_check") in result["answer"]
    assert phrase(lang, "wellbeing_short") in result["answer"]
    assert phrase(lang, "available_help" if ready else "upload_invite") in result["answer"]
    assert not result["evidence"] and result["evaluation"] is None


@pytest.mark.parametrize("state,key,status", [
    ("processing","processing","document_processing"),
    ("failed","upload_failed","document_failed"),
    ("unavailable","unavailable","retrieval_unavailable"),
])
def test_document_readiness_does_not_prevent_social_conversation(state,key,status):
    for utterance,act in [("Can you explain my report?","document"),("Can you hear me?","audio_check")]:
        request=QueryRequest(question=utterance,response_language="en")
        request._voice_document_state=state
        _,intent,result=plan_turn(request,classify_intent(utterance),{"active_doc_id":"doc"},lambda *_:VoicePlan(act=act))
        assert intent is None
        assert phrase("en",key) in result["message"]
        assert result["status"]==("success" if act=="audio_check" else status)


@pytest.mark.parametrize("text", ["Yes","No","Hmm","Okay","Hi","Thanks"])
def test_short_utterances_keep_previous_language(text):
    result=detect_voice_language(text,"kn","en-IN")
    assert result["language"]=="kn" and result["source"]=="fallback"


def test_explicit_unsupported_locale_not_overridden_by_short_utterance():
    assert detect_voice_language("yes","kn","fr-FR")["language"]=="und"


def test_confident_spoken_switch_resumes_auto():
    conversation=SimpleNamespace(speech_output_language="fixed:kn")
    assert _voice_output(conversation,"kn","fallback")=="kn"
    assert _voice_output(conversation,"hi","prisma")=="hi"
    assert conversation.speech_output_language=="auto"


def test_processing_and_orphaned_job_state(monkeypatch,tmp_path):
    import fcntl
    import json
    from app.services import voice_document_state as state
    monkeypatch.setattr(state,"get_user_storage_dir",lambda _:tmp_path)
    jobs=tmp_path/"upload_jobs"
    jobs.mkdir()
    path=jobs/"synthetic.json"
    path.write_text(json.dumps({"status":"processing"}))
    with (tmp_path/".ingestion.lock").open("a+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        assert voice_document_state(1,None)=="processing"
    assert voice_document_state(1,None)=="failed"
    path.write_text(json.dumps({"status":"failed"}))
    assert voice_document_state(1,None)=="failed"


@pytest.mark.parametrize("question",[
    "What time is dinner according to the uploaded schedule?",
    "What is the company doing according to the report?",
    "What activities are scheduled for the morning?",
])
def test_semantic_document_intent_wins_over_social_words(question):
    result,seen=query(question,plan=VoicePlan(act="document"))
    assert result["evidence"] and seen["retrieval_query"]==question


def test_substantive_voice_plan_rejects_acknowledgement_and_falls_back(monkeypatch):
    from app.services import voice_dialogue
    from test_llm_providers import gateway_for

    class Provider:
        def __init__(self, act):
            self.act=act
        def with_structured_output(self, schema, **kwargs):
            return self
        def invoke(self, messages):
            return VoicePlan(act=self.act)
    gateway=gateway_for(Provider("acknowledge"),Provider("document"),retries=0)
    monkeypatch.setattr(voice_dialogue,"get_llm",lambda _:gateway)
    plan=voice_dialogue.semantic_plan("What time is dinner according to the uploaded schedule?","","en",True,"AUTO")
    assert plan.act=="document"
