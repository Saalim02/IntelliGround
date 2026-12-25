import uuid

import pytest
from fastapi.testclient import TestClient

from app.api.routes import query as query_route
from app.main import app
from app.models.evaluation_models import EvaluationDecision, EvaluationResult
from app.models.security_models import SecurityCheckResult, SecurityDecision
from app.services import rag_orchestration_service
from app.services.security.auth_service import create_access_token, create_user


client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_ask_rate_limit():
    # Other API tests share the application middleware and can legitimately
    # consume the process-local /api/ask test quota.
    from app.main import _rate_limiters

    _rate_limiters["/api/ask"].reset()
    yield


def _user_and_headers(label: str):
    from app.core.database import SessionLocal

    db = SessionLocal()
    try:
        user = create_user(
            db,
            f"ask-authorization-{label}-{uuid.uuid4().hex}@example.com",
            "AskAuthorizationPass123!",
        )
        return user.id, {"Authorization": f"Bearer {create_access_token(user.id)}"}
    finally:
        db.close()


def _allow_semantic_security(monkeypatch):
    monkeypatch.setattr(
        query_route,
        "classify_question_semantically",
        lambda **_kwargs: SecurityCheckResult(
            decision=SecurityDecision.ALLOW,
            is_safe=True,
            risk_score=0.0,
            reasons=["Test request explicitly allowed."],
        ),
    )


def _configure_deterministic_qa(monkeypatch, active_documents, captured):
    monkeypatch.delenv("RAG_ACCESS_PASSWORD", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "server-provider-test-key")

    def resolve_provider(*, user, access_password="", user_openai_api_key=""):
        captured.update({
            "user_id": user.id,
            "api_key": "server-provider-test-key",
            "access_password": access_password,
            "user_openai_api_key": user_openai_api_key,
        })
        return "server-provider-test-key"

    monkeypatch.setattr(query_route, "resolve_configured_provider_api_key", resolve_provider)
    monkeypatch.setattr(
        query_route,
        "get_active_document",
        lambda user_id: active_documents.get(user_id),
    )
    monkeypatch.setattr(
        rag_orchestration_service,
        "classify_intent",
        lambda *_args, **_kwargs: rag_orchestration_service.IntentClassification(
            intent=rag_orchestration_service.IntentType.DOCUMENT_QUERY,
            confidence=0.99,
            requires_retrieval=True,
            retrieval_strategy="HYBRID",
            requires_evaluation=True,
            response_action="RUN_DOCUMENT_QUERY",
        ),
    )
    _allow_semantic_security(monkeypatch)

    def retrieve(question, user_id=None, **_kwargs):
        active = active_documents.get(user_id)
        if not active:
            return {
                "status": "error",
                "active_document": None,
                "confidence": "low",
                "best_score": None,
                "average_score": None,
                "retrieved_chunks": [],
                "evidence": [],
                "message": "No active document belongs to this user.",
            }
        return {
            "status": "success",
            "active_document": active["active_filename"],
            "document_id": active["active_doc_id"],
            "confidence": "high",
            "best_score": 0.92,
            "average_score": 0.88,
            "retrieved_chunks": [{
                "chunk_id": 7,
                "file_name": active["active_filename"],
                "page_number": 2,
                "text": "The synthetic document uses hybrid retrieval.",
                "score": 0.92,
                "doc_id": active["active_doc_id"],
            }],
            "evidence": [{
                "page_number": 2,
                "chunk_id": 7,
                "snippet": "The synthetic document uses hybrid retrieval.",
                "image_path": f"/api/page-images/{active['active_doc_id']}/page_2.png",
            }],
            "dense_candidate_count": 3,
            "sparse_candidate_count": 2,
            "fused_candidate_count": 2,
            "reranked_candidate_count": 1,
            "reranker_enabled": True,
            "reranker_status": "success",
            "retrieval_stage_timings": {},
        }

    monkeypatch.setattr(query_route, "retrieve_relevant_chunks", retrieve)
    monkeypatch.setattr(
        query_route,
        "generate_grounded_answer",
        lambda question, retrieved_chunks, api_key, **_kwargs: (
            "The synthetic document uses hybrid retrieval."
        ),
    )
    monkeypatch.setattr(
        query_route,
        "evaluate_rag_response",
        lambda question, answer, retrieved_chunks, evidence, api_key, use_llm_judges: EvaluationResult(
            evaluation_id=f"ask-test-{uuid.uuid4().hex}",
            question=question,
            answer=answer,
            retrieval_quality=0.95,
            source_relevance=0.95,
            grounding=1.0,
            answer_correctness=0.95,
            citation_quality=1.0,
            overall_confidence=0.96,
            decision=EvaluationDecision.AUTO_APPROVE,
            reasons=["Synthetic evidence supports the answer."],
        ),
    )
    monkeypatch.setattr(query_route, "save_evaluation", lambda *_args, **_kwargs: None)


def test_authenticated_normal_user_asks_with_backend_provider_and_evidence(monkeypatch):
    user_id, headers = _user_and_headers("owner")
    active_documents = {
        user_id: {
            "active_doc_id": "ask-owned-document",
            "active_filename": "non-sensitive.pdf",
            "evidence_language": "en",
        }
    }
    captured = {}
    _configure_deterministic_qa(monkeypatch, active_documents, captured)

    response = client.post(
        "/api/ask",
        headers=headers,
        json={"question": "How does retrieval work?"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success"
    assert body["document_id"] == "ask-owned-document"
    assert body["answer"]
    assert body["evidence"][0]["page_number"] == 2
    assert body["evidence"][0]["chunk_id"] == 7
    assert body["retrieved_chunks"][0]["chunk_id"] == 7
    assert body["retrieved_chunks"][0]["page_number"] == 2
    assert captured["api_key"] == "server-provider-test-key"
    assert captured["access_password"] == ""
    assert captured["user_openai_api_key"] == ""


def test_unauthenticated_ask_remains_rejected():
    response = client.post("/api/ask", json={"question": "How does retrieval work?"})

    assert response.status_code == 401
    assert response.json()["detail"] == "Authentication required."


def test_user_cannot_ask_against_another_users_active_document(monkeypatch):
    owner_id, _owner_headers = _user_and_headers("owner-isolation")
    attacker_id, attacker_headers = _user_and_headers("attacker-isolation")
    active_documents = {
        owner_id: {
            "active_doc_id": "owner-only-document",
            "active_filename": "owner-only.pdf",
            "evidence_language": "en",
        }
    }
    captured = {}
    _configure_deterministic_qa(monkeypatch, active_documents, captured)

    response = client.post(
        "/api/ask",
        headers=attacker_headers,
        json={"question": "Tell me about the owner document."},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] is None
    assert body["evidence"] == []
    assert body["active_document"] is None
    assert body["document_id"] is None
    assert captured["user_id"] == attacker_id


def test_developer_settings_remain_protected_for_normal_user(monkeypatch):
    _user_id, headers = _user_and_headers("developer-protection")
    monkeypatch.setenv("DEVELOPER_ACCESS_PASSWORD", "developer-only-secret")

    response = client.get("/api/developer/dashboard", headers=headers)

    assert response.status_code == 403
