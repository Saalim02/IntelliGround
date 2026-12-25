"""Test-client compatibility helpers.

Starlette's synchronous TestClient hangs in the current environment while
waiting for its AnyIO blocking portal. Use the supported ASGI transport through
httpx's async client instead, while keeping the synchronous test API and cookie
behaviour used by the existing tests.
"""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from http.cookies import SimpleCookie
from typing import Any

import httpx
import fastapi.testclient
import anyio.to_thread

# The repository .env enables LangSmith for local application runs. Tests must
# not synchronously contact an external observability endpoint: ordinary test
# cases should measure application behavior, while LangSmith-specific tests
# explicitly enable tracing through monkeypatch.
os.environ.setdefault("LANGSMITH_TRACING", "false")

_test_runtime = TemporaryDirectory(prefix="intelliground-pytest-")
_runtime = Path(_test_runtime.name)
os.environ["INTELLIGROUND_STORAGE_DIR"] = str(_runtime / "storage")
os.environ["INTELLIGROUND_LOG_DIR"] = str(_runtime / "logs")
os.environ["DATABASE_URL"] = f"sqlite:///{_runtime / 'test.db'}"
os.environ["OPENAI_API_KEY"] = "pytest-openai-key"
os.environ["EVON_API_KEY"] = "pytest-evon-key"
os.environ["GNANI_API_KEY"] = "pytest-gnani-key"
os.environ["JWT_SECRET_KEY"] = "pytest-only-signing-key-at-least-32-characters"


async def _run_sync_without_worker(
    func: Any,
    *args: Any,
    **_: Any,
) -> Any:
    """Work around the unavailable AnyIO worker pool in this test runtime."""
    return func(*args)


anyio.to_thread.run_sync = _run_sync_without_worker


class ASGISyncTestClient:
    __test__ = False

    def __init__(
        self,
        app: Any,
        base_url: str = "http://testserver",
        *,
        follow_redirects: bool = True,
        **_: Any,
    ) -> None:
        self.app = app
        self.base_url = base_url
        self.follow_redirects = follow_redirects
        self.cookies = httpx.Cookies()

    async def _request_async(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> httpx.Response:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url=self.base_url,
            cookies=self.cookies,
            follow_redirects=kwargs.pop(
                "follow_redirects",
                self.follow_redirects,
            ),
        ) as client:
            response = await client.request(method, url, **kwargs)
            self.cookies.update(response.cookies)
            for set_cookie in response.headers.get_list("set-cookie"):
                parsed = SimpleCookie()
                parsed.load(set_cookie)
                for name, morsel in parsed.items():
                    if morsel["max-age"] == "0":
                        self.cookies.delete(name)
            return response

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        return asyncio.run(self._request_async(method, url, **kwargs))

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)

    def put(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("PUT", url, **kwargs)

    def patch(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("PATCH", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("DELETE", url, **kwargs)

    def options(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("OPTIONS", url, **kwargs)

    def __enter__(self) -> "ASGISyncTestClient":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


fastapi.testclient.TestClient = ASGISyncTestClient
