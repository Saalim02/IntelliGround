import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core import config
from app.models.auth_models import User
from app.services.security.auth_dependencies import get_current_user
from app.services import document_intelligence_service as intelligence


def _active_document():
    return {
        "active_doc_id": "owned-document",
        "active_filename": "non-sensitive.pdf",
        "evidence_language": "en",
    }


def _response_for(endpoint: str, language: str = "en") -> dict:
    base = {
        "status": "success",
        "active_document": "non-sensitive.pdf",
        "response_language": language,
        "response_length": "medium",
        "unsupported_items": [],
        "message": "generated",
    }
    if endpoint == "summary":
        base.update({
            "short_summary": "A grounded summary.",
            "detailed_summary": "A grounded detailed summary.",
            "evidence": [],
            "main_conclusions": [],
            "topics": [],
        })
    elif endpoint == "topics":
        base["topics"] = []
    else:
        base["questions"] = []
    return base


@pytest.mark.parametrize("endpoint", ["summary", "topics", "questions"])
def test_authenticated_document_intelligence_uses_server_provider_without_project_password(
    monkeypatch, endpoint
):
    user = User(id=991, email="ordinary-document-user@example.com", is_active=True)
    app.dependency_overrides[get_current_user] = lambda: user
    captured = {}
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "server-provider-test-key")
        monkeypatch.delenv("RAG_ACCESS_PASSWORD", raising=False)
        monkeypatch.setattr(
            "app.api.routes.document_intelligence.get_active_document",
            lambda _user_id: _active_document(),
        )

        def generate(_user_id, api_key, **_kwargs):
            captured["api_key"] = api_key
            return _response_for(endpoint)

        monkeypatch.setattr(
            f"app.api.routes.document_intelligence.generate_document_{endpoint}",
            generate,
        )
        monkeypatch.setattr(
            "app.api.routes.document_intelligence._persist_panel",
            lambda _request, _user, _db, _kind, result, _language: result,
        )

        response = TestClient(app).post(
            f"/api/document/{endpoint}",
            json={"document_id": "owned-document", "response_language": "en"},
        )

        assert response.status_code == 200, response.text
        assert captured["api_key"] == "server-provider-test-key"
        assert "project access password" not in response.text.lower()
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_startup_validation_does_not_require_project_password_for_document_intelligence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "server-provider-test-key")
    monkeypatch.setenv("JWT_SECRET_KEY", "jwt-secret-for-test")
    monkeypatch.delenv("RAG_ACCESS_PASSWORD", raising=False)

    config.validate_required_environment()


def test_unauthenticated_document_summary_is_rejected():
    response = TestClient(app).post(
        "/api/document/summary",
        json={"response_language": "en"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Authentication required."


def test_legacy_summary_and_suggestions_routes_use_server_provider(monkeypatch):
    user = User(id=995, email="legacy-document-user@example.com", is_active=True)
    app.dependency_overrides[get_current_user] = lambda: user
    captured = []
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "server-provider-test-key")
        monkeypatch.delenv("RAG_ACCESS_PASSWORD", raising=False)
        monkeypatch.setattr(
            "app.api.routes.summary.resolve_configured_provider_api_key",
            lambda **_kwargs: captured.append("summary-key") or "server-provider-test-key",
        )
        monkeypatch.setattr(
            "app.api.routes.suggested_questions.resolve_configured_provider_api_key",
            lambda **_kwargs: captured.append("questions-key") or "server-provider-test-key",
        )
        monkeypatch.setattr(
            "app.api.routes.summary.generate_pdf_summary",
            lambda api_key, user_id: {
                "status": "success", "active_document": "non-sensitive.pdf",
                "summary": "A grounded summary.", "key_topics": ["probe"],
                "message": f"generated-{api_key}-{user_id}",
            },
        )
        monkeypatch.setattr(
            "app.api.routes.suggested_questions.generate_suggested_questions",
            lambda api_key, user_id, response_language=None: {
                "status": "success", "active_document": "non-sensitive.pdf",
                "response_language": response_language, "suggested_questions": ["What is the probe about?"],
                "message": f"generated-{api_key}-{user_id}",
            },
        )

        summary_response = TestClient(app).post("/api/summary", json={"question": "summary"})
        questions_response = TestClient(app).post(
            "/api/suggested-questions",
            json={"question": "questions", "response_language": "en"},
        )

        assert summary_response.status_code == 200, summary_response.text
        assert questions_response.status_code == 200, questions_response.text
        assert captured == ["summary-key", "questions-key"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_document_summary_rejects_a_document_that_is_not_owned_and_active(monkeypatch):
    user = User(id=992, email="document-isolation@example.com", is_active=True)
    app.dependency_overrides[get_current_user] = lambda: user
    try:
        monkeypatch.setattr(
            "app.api.routes.document_intelligence.get_active_document",
            lambda _user_id: _active_document(),
        )
        monkeypatch.setattr(
            "app.api.routes.document_intelligence.generate_document_summary",
            lambda *_args, **_kwargs: pytest.fail("provider must not run for another document"),
        )

        response = TestClient(app).post(
            "/api/document/summary",
            json={"document_id": "another-users-document", "response_language": "en"},
        )

        assert response.status_code == 409
        assert "not the active document" in response.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_developer_settings_remain_protected_from_an_ordinary_authenticated_user():
    user = User(id=993, email="ordinary-user@example.com", is_active=True)
    app.dependency_overrides[get_current_user] = lambda: user
    try:
        response = TestClient(app).get("/api/developer/providers")
        assert response.status_code == 403
        assert response.json()["detail"] == "Developer access required."
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_provider_failure_is_returned_as_a_structured_generation_error(monkeypatch):
    user = User(id=994, email="provider-failure@example.com", is_active=True)
    app.dependency_overrides[get_current_user] = lambda: user
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "server-provider-test-key")
        monkeypatch.setattr(
            "app.api.routes.document_intelligence.get_active_document",
            lambda _user_id: _active_document(),
        )
        monkeypatch.setattr(
            "app.api.routes.document_intelligence.generate_document_summary",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                intelligence.DocumentIntelligenceGenerationError(
                    "Configured provider authentication failed.",
                    category="provider_authentication_error",
                    stage="generation",
                    provider="openai",
                    model="test-model",
                    retry_attempted=False,
                )
            ),
        )

        response = TestClient(app).post(
            "/api/document/summary",
            json={"document_id": "owned-document", "response_language": "en"},
        )

        assert response.status_code == 502
        detail = response.json()["detail"]
        assert detail["failure_category"] == "provider_authentication_error"
        assert detail["provider"] == "openai"
        assert "server-provider-test-key" not in response.text
    finally:
        app.dependency_overrides.pop(get_current_user, None)
