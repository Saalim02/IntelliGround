import asyncio
import json
from pathlib import Path

from fastapi import Request
from fastapi.responses import PlainTextResponse

from app import main
from app.main import RATE_LIMIT_RULES
from app.services.security.auth_service import create_access_token
from app.services.security.rate_limiter import RateLimiter


def _request(
    path: str,
    token: str,
    host: str = "127.0.0.1",
    method: str = "POST",
) -> Request:
    raw_headers = [
        (b"authorization", f"Bearer {token}".encode()),
    ]
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": raw_headers,
        "client": (host, 12345),
        "scheme": "http",
        "server": (host, 8000),
        "query_string": b"",
    }
    return Request(scope)


def _run_request(request: Request, calls: list[int]):
    async def call_next(_request):
        calls.append(1)
        return PlainTextResponse("accepted", status_code=202)

    return asyncio.run(main.rate_limit_middleware(request, call_next))


def test_upload_requests_within_configured_limit_are_allowed(monkeypatch):
    max_requests, window_seconds = RATE_LIMIT_RULES["/api/upload-pdf"]
    limiter = RateLimiter(max_requests=max_requests, window_seconds=window_seconds)
    monkeypatch.setitem(main._rate_limiters, "/api/upload-pdf", limiter)
    token = create_access_token(901, 0)
    calls = []

    responses = [
        _run_request(_request("/api/upload-pdf", token), calls)
        for _ in range(max_requests)
    ]

    assert [response.status_code for response in responses] == [202] * max_requests
    assert len(calls) == max_requests


def test_upload_rate_limit_returns_retry_after(monkeypatch):
    limiter = RateLimiter(max_requests=1, window_seconds=60)
    monkeypatch.setitem(main._rate_limiters, "/api/upload-pdf", limiter)
    token = create_access_token(902, 0)
    calls = []

    assert _run_request(_request("/api/upload-pdf", token), calls).status_code == 202
    blocked = _run_request(_request("/api/upload-pdf", token), calls)

    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60
    body = json.loads(blocked.body)
    assert "try again in" in body["detail"].lower()
    assert len(calls) == 1


def test_authenticated_users_have_independent_upload_limits(monkeypatch):
    limiter = RateLimiter(max_requests=1, window_seconds=60)
    monkeypatch.setitem(main._rate_limiters, "/api/upload-pdf", limiter)
    first_user = create_access_token(903, 0)
    second_user = create_access_token(904, 0)
    calls = []

    assert _run_request(_request("/api/upload-pdf", first_user), calls).status_code == 202
    assert _run_request(_request("/api/upload-pdf", first_user), calls).status_code == 429
    assert _run_request(_request("/api/upload-pdf", second_user), calls).status_code == 202
    assert len(calls) == 2


def test_non_post_upload_requests_do_not_consume_upload_limit(monkeypatch):
    limiter = RateLimiter(max_requests=1, window_seconds=60)
    monkeypatch.setitem(main._rate_limiters, "/api/upload-pdf", limiter)
    token = create_access_token(905, 0)
    calls = []

    assert _run_request(_request("/api/upload-pdf", token, method="GET"), calls).status_code == 202
    assert _run_request(_request("/api/upload-pdf", token), calls).status_code == 202
    assert len(calls) == 2


def test_frontend_upload_has_no_automatic_duplicate_or_429_retry():
    source = Path("frontend/intelliground-web/src/App.tsx").read_text(encoding="utf-8")
    start = source.index("async function uploadFileSafe")
    end = source.index("\n function retryUpload", start)
    upload_implementation = source[start:end]

    assert "if(uploadActiveRef.current||uploadRetryAfter>0)return" in upload_implementation
    assert "uploadRetryAfter" in upload_implementation
    assert "retryAfter" in upload_implementation
    assert upload_implementation.count("api('/upload-pdf',{method:'POST',body})") == 1
    assert "setTimeout(()=>void uploadFileSafe" not in upload_implementation

    status_start = source.index("function UploadStatus")
    status_implementation = source[status_start:]
    assert "disabled={retryDisabled}" in status_implementation
    assert "Retry upload in ${retryAfter}s" in status_implementation
