import os
from uuid import uuid4
from dotenv import load_dotenv
from app.core.logging_config import configure_application_logging

# -----------------------------------
# LOAD ENV VARIABLES
# -----------------------------------
load_dotenv()
# LangChain can trace automatically when LangSmith is enabled. Keep raw
# inputs and outputs out of those traces as well as our explicit metadata runs.
os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"
configure_application_logging()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import logging
from app.services.language_registry import failure_message
from app.services.llm.base import LLMProviderError
from app.services.voice_response_templates import localized_voice_message

from app.services.performance_service import performance_context, measure
from app.core.config import MAX_FILE_SIZE_MB
from app.services.security.rate_limiter import RateLimiter
from app.services.security.auth_service import decode_access_token

from app.services.security.audit_logger import (
    log_security_event,
)

from app.api.routes.auth import router as auth_router

from app.core.database import init_db

from app.api.routes.upload import (
    router as upload_router
)

from app.api.routes.query import (
    router as query_router
)

from app.api.routes.summary import (
    router as summary_router
)

from app.api.routes.suggested_questions import (
    router as suggested_questions_router
)

from app.api.routes.page_images import (
    router as page_images_router
)
from app.api.routes.document_intelligence import (
    router as document_intelligence_router,
)
from app.api.routes.voice import router as voice_router
from app.api.routes.developer import router as developer_router
from app.api.routes.conversations import router as conversations_router

from app.core.config import (
    FRONTEND_URL,
    validate_required_environment,
)

# -----------------------------------
# ENVIRONMENT VALIDATION
# -----------------------------------
validate_required_environment()

# -----------------------------------
# DATABASE INITIALIZATION
# -----------------------------------
init_db()

# -----------------------------------
# FASTAPI APP
# -----------------------------------
app = FastAPI()
logger = logging.getLogger(__name__)


@app.exception_handler(LLMProviderError)
async def generation_error_handler(request: Request, exc: LLMProviderError):
    language = getattr(exc, "response_language", None)
    if exc.category == "safety_refusal":
        return JSONResponse(status_code=422, content={"detail": {
            "code": "GENERATION_DECLINED", "message": localized_voice_message(language or "en", "safe_refusal"),
        }})
    return JSONResponse(status_code=503, content={"detail": {
        "code": {"invalid_grounding":"GROUNDING_VALIDATION_FAILED",
                 "wrong_language":"WRONG_RESPONSE_LANGUAGE",
                 "language_recovery_failed":"LANGUAGE_RECOVERY_FAILED",
                 "evaluation_unavailable":"EVALUATION_UNAVAILABLE"}.get(exc.category, "GENERATION_UNAVAILABLE"), "message": failure_message(language, exc.category),
    }})


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error.get("loc", []))
        message = str(error.get("msg", "Invalid request."))
        errors.append({"loc": error.get("loc", []), "msg": message, "type": error.get("type", "value_error")})
        logger.warning(
            "request validation failed: endpoint=%s document_id=%s response_language=%s validation_location=%s validation_message=%s",
            request.url.path,
            "redacted",
            "redacted",
            location,
            message,
        )
    return JSONResponse(status_code=422, content={"detail": errors})

# -----------------------------------
# RATE LIMITING
# -----------------------------------
RATE_LIMIT_RULES = {
    "/api/ask": (10, 60),
    "/api/upload-pdf": (5, 60),
    "/api/summary": (5, 60),
    "/api/voice/transcribe": (30, 60),
    "/api/voice/synthesize-answer": (30, 60),
    "/api/voice/voices/preview": (30, 60),
    "/api/suggested-questions": (10, 60),
}


def _rate_limit_client_id(request: Request, path: str) -> str:
    """Use a verified access-token subject when available.

    Authenticated users must not share an upload quota merely because they
    share a browser, NAT gateway, or loopback address. Invalid or anonymous
    requests deliberately fall back to the client IP so the endpoint remains
    protected before authentication can run.
    """
    token = None
    authorization = request.headers.get("authorization", "")
    scheme, _, value = authorization.partition(" ")
    if scheme.lower() == "bearer" and value.strip():
        token = value.strip()
    if token is None:
        token = request.cookies.get("access_token")

    if token:
        try:
            user_id, _ = decode_access_token(token)
            return f"user:{user_id}:{path}"
        except Exception:
            # The authentication dependency remains the source of truth for
            # access. This fallback only selects the abuse-protection bucket.
            pass

    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}:{path}"

_rate_limiters = {
    path: RateLimiter(
        max_requests=max_requests,
        window_seconds=window_seconds,
    )
    for path, (max_requests, window_seconds)
    in RATE_LIMIT_RULES.items()
}


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    path = request.url.path

    limiter = _rate_limiters.get(path)

    # Only the upload submission mutates state and consumes the upload
    # allowance. A stray GET/HEAD/OPTIONS request must not burn a PDF slot.
    should_limit = limiter is not None and not (
        path == "/api/upload-pdf" and request.method != "POST"
    )

    if should_limit:
        client_id = _rate_limit_client_id(request, path)

        if not limiter.is_allowed(client_id):
            retry_after = limiter.retry_after(client_id)

            log_security_event(
                "rate_limit_blocked",
                endpoint=path,
                client_id=client_id,
                decision="BLOCK",
                reasons=["Request rate limit exceeded."],
            )

            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        (
                            "Upload rate limit exceeded. "
                            if path == "/api/upload-pdf"
                            else "Request rate limit exceeded. "
                        ) + f"Please try again in {retry_after} seconds."
                    )
                },
                headers={
                    "Retry-After": str(retry_after)
                },
            )

    if path == "/api/upload-pdf" and request.method == "POST":
        # Reject oversized declared bodies before multipart spooling. The
        # streaming file limit remains authoritative without Content-Length.
        size = request.headers.get("content-length", "0")
        if not size.isdecimal() or len(size)>20 or int(size) > (MAX_FILE_SIZE_MB+1)*1024*1024:
            return JSONResponse(status_code=413,content={"detail":"Upload exceeds the size limit."})
    request_id = uuid4().hex
    with performance_context(request_id=request_id), measure("http.request"):
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


# -----------------------------------
# CORS
# -----------------------------------
allowed_frontend_origins = [
    FRONTEND_URL,
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:5175",
    "http://127.0.0.1:5175",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]

# Remove duplicate origins while preserving order
allowed_frontend_origins = list(dict.fromkeys(allowed_frontend_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_frontend_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------
# ROOT
# -----------------------------------
@app.get("/")
def root():

    return {
        "message":
        "Evidence-Based RAG Backend Running Successfully 🚀"
    }


# -----------------------------------
# HEALTH CHECK
# -----------------------------------
@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# -----------------------------------
# REGISTER ROUTES
# -----------------------------------
app.include_router(
    upload_router,
    prefix="/api",
    tags=["Upload"]
)

app.include_router(
    query_router,
    prefix="/api",
    tags=["Query"]
)

app.include_router(
    summary_router,
    prefix="/api",
    tags=["Summary"]
)

app.include_router(
    suggested_questions_router,
    prefix="/api",
    tags=["Suggested Questions"]
)

app.include_router(
    page_images_router,
    prefix="/api",
    tags=["Page Images"]
)
app.include_router(
    document_intelligence_router,
    prefix="/api",
)
app.include_router(
    auth_router,
    prefix="/api",
)
app.include_router(
    voice_router,
    prefix="/api",
)
app.include_router(
    developer_router,
    prefix="/api",
)
app.include_router(
    conversations_router,
    prefix="/api",
)
