import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import jwt
import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient

from app.api.routes import auth as auth_routes
from app.api.routes import document_intelligence
from app.api.routes import upload
from app.core.database import SessionLocal
from app.main import app
from app.models.auth_models import User
from app.models.auth_schemas import LoginRequest
from app.services.security import auth_dependencies
from app.services.security.auth_rate_limit import LOGIN_RATE_LIMITER
from app.services.security.auth_service import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    create_access_token,
    create_user,
    get_jwt_secret,
)


client = TestClient(app)


def _create_browser_test_user(password="RefreshPass123!"):
    db = SessionLocal()
    try:
        user = create_user(
            db,
            f"browser-refresh-{uuid.uuid4().hex}@example.com",
            password,
        )
        return user
    finally:
        db.close()


def _login_client(user, password="RefreshPass123!"):
    LOGIN_RATE_LIMITER.reset()
    browser = TestClient(app)
    response = browser.post(
        "/api/auth/login",
        json={"email": user.email, "password": password},
    )
    assert response.status_code == 200, response.text
    return browser


def _request(cookie: str | None = None) -> Request:
    headers = []
    if cookie:
        headers.append((b"cookie", cookie.encode()))
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/auth/me",
            "raw_path": b"/api/auth/me",
            "query_string": b"",
            "headers": headers,
            "scheme": "http",
            "server": ("localhost", 8000),
            "client": ("testclient", 50000),
            "root_path": "",
        }
    )


def test_login_sets_browser_session_cookie_attributes(monkeypatch):
    user = SimpleNamespace(
        id=23,
        email="recovered@example.com",
        auth_provider="local",
        is_active=True,
        first_name=None,
        last_name=None,
        onboarding_completed=False,
        token_version=0,
    )
    monkeypatch.setattr(auth_routes, "authenticate_user", lambda **_: user)
    monkeypatch.setattr(auth_routes, "create_access_token", lambda *args, **kwargs: "jwt-test-token")
    monkeypatch.setattr(auth_routes, "check_auth_rate_limit", lambda *args: None)

    response = auth_routes.login(
        _request(),
        LoginRequest(email="recovered@example.com", password="password"),
        db=object(),
    )

    cookies = response.headers.getlist("set-cookie")
    assert any(
        value.startswith("access_token=jwt-test-token;")
        and "HttpOnly" in value
        and "Path=/" in value
        and "SameSite=lax" in value
        and f"Max-Age={ACCESS_TOKEN_EXPIRE_MINUTES * 60}" in value
        and "Secure" not in value
        for value in cookies
    )
    assert any(value.startswith("intelliground_session=1;") for value in cookies)


def test_cookie_session_is_read_by_auth_dependency_and_me_route(monkeypatch):
    user = SimpleNamespace(
        id=23,
        email="recovered@example.com",
        auth_provider="local",
        is_active=True,
        first_name="Recovered",
        last_name="User",
        onboarding_completed=False,
        token_version=0,
    )

    class Query:
        def filter(self, *_args):
            return self

        def first(self):
            return user

    class Database:
        def query(self, *_args):
            return Query()

    token = create_access_token(user.id, user.token_version)
    current = auth_dependencies.get_current_user(
        _request(f"access_token={token}"),
        credentials=None,
        db=Database(),
    )
    assert current is user
    assert auth_routes.get_me(current).email == user.email

    monkeypatch.setattr(document_intelligence, "get_active_document", lambda user_id: {
        "active_doc_id": "recovered-document",
        "active_filename": "recovered.pdf",
    })
    assert document_intelligence.current_document(current)["status"] == "success"


def test_protected_dependency_rejects_missing_browser_cookie():
    with pytest.raises(HTTPException) as error:
        auth_dependencies.get_current_user(
            _request(),
            credentials=None,
            db=object(),
        )
    assert error.value.status_code == 401
    assert error.value.detail == "Authentication required."


def test_document_and_upload_routes_use_cookie_auth_dependency():
    def dependency_calls(dependant):
        calls = []
        for child in dependant.dependencies:
            calls.append(child.call)
            calls.extend(dependency_calls(child))
        return calls

    document_route = next(
        route for route in document_intelligence.router.routes
        if route.path == "/document/current"
    )
    upload_route = next(
        route for route in upload.router.routes
        if route.path == "/upload-pdf"
    )
    assert auth_dependencies.get_current_user in dependency_calls(document_route.dependant)
    assert auth_dependencies.get_current_user in dependency_calls(upload_route.dependant)


def test_frontend_uses_one_loopback_host_and_includes_cookies():
    from pathlib import Path

    source = Path("frontend/intelliground-web/src/App.tsx").read_text(encoding="utf-8")
    env = Path(".env").read_text(encoding="utf-8")
    assert "credentials:'include'" in source
    assert "http://127.0.0.1:8000/api" not in source
    assert "VITE_API_BASE_URL=http://localhost:8000/api" in env
    assert "intelliground-auth-expired" in source
    assert "/auth/logout" in source


def test_active_multipart_upload_uses_cookie_enabled_api_client():
    from pathlib import Path

    source = Path("frontend/intelliground-web/src/App.tsx").read_text(encoding="utf-8")
    upload_start = source.index("async function uploadFileSafe")
    upload_end = source.index("\n function retryUpload", upload_start)
    upload_implementation = source[upload_start:upload_end]
    assert "api('/upload-pdf',{method:'POST',body})" in upload_implementation
    assert "credentials:'include'" in source


def test_login_me_and_page_refresh_keep_the_same_cookie_session():
    user = _create_browser_test_user()
    browser = _login_client(user)

    assert browser.get("/api/auth/me").status_code == 200

    # A page refresh creates new application state but retains the browser's
    # cookie jar. Copying that jar to a fresh client models the same request
    # lifecycle without exposing the HttpOnly token to application code.
    refreshed_browser = TestClient(app)
    refreshed_browser.cookies.update(browser.cookies)
    response = refreshed_browser.get("/api/auth/me")

    assert response.status_code == 200
    assert response.json()["id"] == user.id


def test_expired_jwt_is_rejected_cleanly():
    user = _create_browser_test_user()
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "sub": str(user.id),
            "type": "access",
            "iat": now - timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES + 2),
            "exp": now - timedelta(minutes=1),
            "token_version": user.token_version,
        },
        get_jwt_secret(),
        algorithm="HS256",
    )

    response = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or expired authentication token."


def test_invalid_jwt_is_rejected_cleanly():
    response = client.get(
        "/api/auth/me",
        headers={"Authorization": "Bearer definitely-not-a-jwt"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or expired authentication token."


@pytest.mark.parametrize("language", ["ml", "pa"])
def test_language_preference_change_does_not_change_authentication(monkeypatch, language):
    user = _create_browser_test_user()
    browser = _login_client(user)
    captured = {}

    monkeypatch.setattr(
        "app.services.document_intelligence_service.get_active_document",
        lambda _user_id: {
            "active_doc_id": "language-test-document",
            "active_filename": "language-test.pdf",
            "response_language": "en",
        },
    )
    monkeypatch.setattr(
        "app.services.document_intelligence_service.update_document_languages",
        lambda user_id, **kwargs: captured.update(user_id=user_id, **kwargs),
    )

    language_response = browser.post(
        "/api/document/language",
        json={"response_language": language},
    )

    assert language_response.status_code == 200
    assert captured["user_id"] == user.id
    assert captured["response_language"] == language
    assert browser.get("/api/auth/me").status_code == 200


def test_user_isolation_remains_intact_after_authenticated_session_restore():
    from app.services.conversation_service import create_conversation

    owner = _create_browser_test_user()
    attacker = _create_browser_test_user()
    db = SessionLocal()
    try:
        stored_owner = db.query(User).filter(User.id == owner.id).first()
        conversation = create_conversation(
            db,
            stored_owner,
            document={
                "active_doc_id": "owner-only-refresh-document",
                "active_filename": "owner-only-refresh.pdf",
            },
            mode="text",
            response_language="en",
            speech_input_language=None,
            speech_output_language=None,
        )
        conversation_id = conversation.id
    finally:
        db.close()

    attacker_token = create_access_token(attacker.id, attacker.token_version)
    response = client.get(
        f"/api/conversations/{conversation_id}",
        headers={"Authorization": f"Bearer {attacker_token}"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."
