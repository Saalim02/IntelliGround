from fastapi import APIRouter, Depends, HTTPException

from app.models.auth_models import User
from app.models.query_models import QueryRequest
from app.models.summary_models import SummaryResponse

from app.services.security.auth_dependencies import get_current_user
from app.services.security.rag_authorization import resolve_configured_provider_api_key
from app.services.summary_service import generate_pdf_summary
from app.services.language_registry import validate_language
from app.services.llm.base import LLMProviderError

router = APIRouter()


@router.post(
    "/summary",
    response_model=SummaryResponse
)
def get_pdf_summary(
    request: QueryRequest,
    current_user: User = Depends(get_current_user),
):
    api_key = resolve_configured_provider_api_key(user=current_user)

    options = {}
    if request.response_language is not None:
        try:
            options["response_language"] = validate_language(request.response_language)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return generate_pdf_summary(api_key, user_id=current_user.id, **options)
    except LLMProviderError as exc:
        exc.response_language = request.response_language
        raise
