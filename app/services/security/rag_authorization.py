import os
import secrets

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.config import LOCAL_DEV_AUTH_BYPASS, LOCAL_DEV_EMAIL
from app.models.auth_models import User


def require_authenticated_user(user: User | None) -> User:
    """
    Ensure the request contains a valid authenticated user.
    """
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=403,
            detail="User account is inactive.",
        )

    return user


def resolve_authorized_api_key(
    *,
    user: User,
    access_password: str = "",
    user_openai_api_key: str = "",
) -> str:
    """
    Resolve an OpenAI API key after JWT authentication.

    Authorization requires either:
      1. the configured project access password, or
      2. a user-provided OpenAI API key.

    User-provided API keys are used only for the current request.
    They are never persisted here.
    """

    require_authenticated_user(user)

    # In local Docker development, the shared local identity may use the
    # backend-configured OpenAI key without sending the project password to
    # the browser. This branch is intentionally narrower than the auth
    # bypass: a normal user account still follows the existing authorization
    # rules even when the local flag is enabled.
    if (
        LOCAL_DEV_AUTH_BYPASS
        and user.email == LOCAL_DEV_EMAIL
        and user.auth_provider == "local-dev"
    ):
        backend_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not backend_key:
            raise HTTPException(
                status_code=500,
                detail="Backend OpenAI API key not configured.",
            )
        return backend_key

    configured_password = os.getenv("RAG_ACCESS_PASSWORD")

    if not configured_password:
        raise HTTPException(
            status_code=500,
            detail="RAG access password is not configured.",
        )

    supplied_password = str(access_password or "")

    if secrets.compare_digest(
        supplied_password,
        configured_password,
    ):
        backend_key = os.getenv("OPENAI_API_KEY")

        if not backend_key:
            raise HTTPException(
                status_code=500,
                detail="Backend OpenAI API key not configured.",
            )

        return backend_key.strip()

    supplied_key = str(user_openai_api_key or "").strip()

    if not supplied_key:
        raise HTTPException(
            status_code=403,
            detail=(
                "Project authorization required. "
                "Provide the project access password "
                "or your own OpenAI API key."
            ),
        )

    if len(supplied_key) < 20:
        raise HTTPException(
            status_code=400,
            detail="Invalid OpenAI API key.",
        )

    return supplied_key


def resolve_configured_provider_api_key(
    *,
    user: User,
    access_password: str = "",
    user_openai_api_key: str = "",
) -> str:
    """
    Resolve the backend-configured provider credential for normal document features.

    Document summaries, key points, and suggested questions are features of an
    authenticated user's own document. They are not project-admin operations,
    so they must not require ``RAG_ACCESS_PASSWORD`` or a browser-supplied API
    key. The provider gateway still selects and authenticates the configured
    primary/fallback provider from the backend environment.

    The empty-string result is intentional for provider configurations whose
    credential is read directly by the gateway (for example, an Evon key). A
    missing provider credential is reported by the generation layer as a
    classified provider-configuration failure rather than as an authorization
    failure.
    """
    # Keep the same call signature as the legacy resolver because the shared
    # QA orchestrator passes request credential fields to its resolver seam.
    # They are deliberately ignored: ordinary document Q&A never authorizes
    # from browser-supplied project passwords or user API keys.
    del access_password, user_openai_api_key
    require_authenticated_user(user)
    return os.getenv("OPENAI_API_KEY", "").strip()
