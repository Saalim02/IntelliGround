import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from app.services import panel_language_service as service
from app.services.language_registry import LANGUAGE_REGISTRY

@pytest.mark.parametrize("source_language", list(LANGUAGE_REGISTRY))
@pytest.mark.parametrize("target", list(LANGUAGE_REGISTRY))
def test_panel_identity_matrix(monkeypatch, source_language, target):
    evidence = [{"chunk_id": 8, "page_number": 3, "text": "The workshop starts at 09:17."}]
    item = {"question": "When?", "canonical_question": "When?", "question_id": "stable",
            "document_version": "v", "question_language": source_language, "evidence": evidence}
    panel = {"status": "success", "response_language": source_language, "short_summary": "09:17",
             "detailed_summary": "Starts at 09:17", "questions": [item],
             "topics": [{**item, "topic_id": "stable", "title": "Time", "explanation": "09:17"}]}
    calls = []
    monkeypatch.setattr(service, "is_language_supported_text", lambda *_: True)
    def invoke(messages, **kwargs):
        fields = json.loads(messages[1].content)["fields"]
        kwargs["output_validator"](AIMessage(content=json.dumps({k: f"{target} {v}" for k,v in fields.items()})))
        calls.append(1)
    monkeypatch.setattr(service, "get_llm", lambda _: SimpleNamespace(invoke=invoke))
    monkeypatch.setattr(service, "get_judge_llm", lambda _: SimpleNamespace(with_structured_output=lambda _: SimpleNamespace(invoke=lambda _: dict(equivalent=True,complete=True,language_correct=True,detected_language=target))))
    monkeypatch.setattr(service, "verify_panel", lambda *args: None)
    result = service.render_panel(panel, evidence, target, "test")
    assert result["response_language"] == target
    assert result["questions"][0]["question_id"] == result["topics"][0]["topic_id"] == "stable"
    assert result["questions"][0]["evidence"] == result["topics"][0]["evidence"] == evidence
    assert result["questions"][0]["canonical_question"] == "When?"
    assert len(calls) == int(source_language != target)
    assert panel["response_language"] == source_language


def test_rendered_cache_is_version_and_owner_scoped(monkeypatch):
    from app.services import panel_cache
    version = ["v1"]
    monkeypatch.setattr(panel_cache, "_version", lambda uid, doc: (uid, doc, version[0]))
    calls = []
    def generate():
        calls.append(1)
        return {"response_language":"kn","topics":[{"title":"Topic"}]}
    out = panel_cache.rendered_panel(1001,"doc","kn","source",generate)
    out["topics"].clear()
    assert panel_cache.rendered_panel(1001,"doc","kn","source",generate)["topics"]
    assert len(calls)==1
    panel_cache.rendered_panel(1002,"doc","kn","source",generate)
    panel_cache.rendered_panel(1001,"doc","kn","other",generate)
    version[0]="v2"
    panel_cache.rendered_panel(1001,"doc","kn","source",generate)
    assert len(calls)==4


def test_switch_route_preserves_saved_identity_and_reuses_cache(monkeypatch):
    from app.api.routes import document_intelligence as route
    from app.core.database import init_db, SessionLocal
    from app.models.auth_models import User
    from app.models.document_intelligence_models import DocumentLanguageRequest
    from app.services.conversation_service import create_conversation
    from app.services.document_registry_service import save_active_document
    from app.services.vector_store_service import create_and_save_vectorstore
    from app.services import vector_store_service
    from app.services.question_provenance import metadata
    from langchain_core.documents import Document
    from test_stage5 import Fake
    import uuid

    init_db()
    monkeypatch.setattr(vector_store_service,"get_embedding_model",lambda:Fake())
    with SessionLocal() as db:
        user=User(email=f"{uuid.uuid4()}@example.org",is_active=True)
        db.add(user)
        db.commit()
        doc_id=str(uuid.uuid4())
        active={"active_doc_id":doc_id,"active_filename":"report.pdf","sha256":"synthetic","response_language":"en"}
        save_active_document(doc_id,"report.pdf",user.id,sha256="synthetic",response_language="en")
        chunk={"doc_id":doc_id,"file_name":"report.pdf","chunk_id":8,"page_number":3,"text":"Workshop starts at 09:17."}
        create_and_save_vectorstore([Document(page_content=chunk["text"],metadata={k:v for k,v in chunk.items() if k!="text"})],user.id,doc_id)
        conversation=create_conversation(db,user,document=active,mode="text",response_language="en",speech_input_language=None,speech_output_language=None)
        identity=metadata(active,"When does the workshop start?","When does the workshop start?","en",[chunk])
        item={**identity,"question":"When does the workshop start?","document_id":doc_id,"supporting_chunk_ids":[8],"supporting_pages":[3],"evidence":[{"chunk_id":8,"page_number":3,"text":chunk["text"]}],"answerability":"validated"}
        source={"status":"success","response_language":"en","response_length":"medium","questions":[item]}
        conversation.questions_json=json.dumps(source)
        db.commit()
        calls=[]
        def invoke(source,evidence,language,key):
            calls.append(language)
            assert evidence[0]["text"]==chunk["text"]
            from copy import deepcopy
            result=deepcopy(source)
            result["response_language"]=language
            result["questions"][0]["question"]="ಕಾರ್ಯಾಗಾರ ಯಾವಾಗ ಆರಂಭವಾಗುತ್ತದೆ?"
            result["questions"][0]["question_language"]=language
            return result
        monkeypatch.setattr(service,"render_panel",invoke)
        def switch(language):
            request=DocumentLanguageRequest(document_id=doc_id,conversation_id=conversation.id,response_language=language)
            route.set_document_language(request,user,db)
            return route.switch_panel_language("questions",request,user,db)
        for lang in ("kn","hi","kn"):
            result=switch(lang)
            assert result["questions"][0]["question_id"]==item["question_id"]
            assert result["questions"][0]["evidence"]==item["evidence"]
        assert calls==["kn","hi"]
        assert json.loads(conversation.questions_json)["_language_source"]==source
        with pytest.raises(Exception) as error:
            route.switch_panel_language("questions",DocumentLanguageRequest(document_id=doc_id,conversation_id=conversation.id,response_language="kn"),SimpleNamespace(id=user.id+10000),db)
        assert error.value.status_code==409
