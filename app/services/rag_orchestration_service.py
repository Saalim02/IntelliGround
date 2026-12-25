"""Shared document-question orchestration for text and voice interfaces."""

from collections import OrderedDict
from threading import Lock
from hashlib import sha256
import inspect
import logging
import time
import re
from functools import wraps
from concurrent.futures import CancelledError
from uuid import uuid4

from app.models.auth_models import User
from app.models.evaluation_models import EvaluationDecision
from app.models.query_models import QueryRequest
from app.services.answer_service import generate_grounded_answer
from app.services.document_registry_service import document_artifacts_available, get_active_document
from app.services.evaluation.evaluation_service import evaluate_rag_response
from app.services.evaluation.evaluation_storage_service import save_evaluation
from app.services.language_detection_service import detect_text_language
from app.services.language_registry import (
    failure_message,
    output_instruction,
    is_language_supported_text,
    localized_text_message,
    validate_language,
)
from app.services.page_retrieval_service import retrieve_pages
from app.services.retrieval_service import retrieve_relevant_chunks, suggestion_evidence, FINAL_EVIDENCE_COUNT
from app.services.security.audit_logger import log_security_event
from app.services.security.guardrails import validate_question
from app.services.security.rag_authorization import (
    resolve_authorized_api_key,
    resolve_configured_provider_api_key,
)
from app.services.security.semantic_guardrail import classify_question_semantically
from app.services.voice_intent_service import (
    classify_intent,
    classify_voice_intent,
    IntentClassification,
    IntentType,
)
from app.services.voice_dialogue import plan_turn, semantic_plan, retrieval_started
from app.services.voice_phrases import phrase
from app.services.emotion_state_service import choose_emotion
from app.services.conversation_resolution_service import resolve_follow_up
from app.services.voice_response_templates import localized_voice_message
from app.services.performance_service import measure, performance_context
from app.services.observability.langsmith_service import observed
from app.services.llm_service import get_llm
from app.services.llm.base import LLMProviderError
from app.services.llm.fallback import FallbackChatModel
from app.services.evaluation.confidence import evaluation_config
from app.services.security.document_guardrails import inspect_retrieved_chunks
from app.services.language_registry import LANGUAGE_NAMES

logger = logging.getLogger(__name__)


def classify_question(confidence: str) -> str:
    return "UNANSWERABLE" if confidence == "low" else "DOCUMENT"


def _retrieval_diagnostics(retrieval_output: dict) -> dict:
    chunks = retrieval_output.get("retrieved_chunks") or []
    diagnostics = {
        **({"document_id": retrieval_output["document_id"]} if retrieval_output.get("document_id") else {}),
        "retrieved_chunk_count": len(chunks),
        "retrieved_chunk_languages": sorted({chunk.get("language") for chunk in chunks if chunk.get("language")}),
        "retrieved_pages": sorted({chunk.get("page_number") for chunk in chunks if chunk.get("page_number") is not None}),
    }
    diagnostics.update({
        key: retrieval_output.get(key)
        for key in (
            "dense_candidate_count",
            "sparse_candidate_count",
            "fused_candidate_count",
            "reranked_candidate_count",
            "retrieval_stage_timings",
            "reranker_enabled",
            "reranker_status",
        )
    })
    return diagnostics


def _unanswerable_response(
    retrieval_output: dict,
    question: str,
    *,
    failure_code: str = "insufficient_evidence",
    confidence: str | None = None,
    response_language: str = "en",
    message: str | None = None,
    selected_emotion: str | None = None,
    detected_emotion: str | None = None,
) -> dict:
    emotion_state = choose_emotion(
        intent="DOCUMENT_QUERY",
        evidence_count=0,
        selected_emotion=selected_emotion,
        settings=None,
    )
    return {
        "status": "error",
        "failure_code": failure_code,
        "response_language": response_language,
        "active_document": retrieval_output["active_document"],
        "question": question,
        "question_type": "UNANSWERABLE",
        "answer": None,
        "confidence": confidence or retrieval_output["confidence"],
        "best_score": retrieval_output["best_score"],
        "average_score": retrieval_output["average_score"],
        "evidence": [],
        "retrieved_chunks": [],
        "message": message or localized_voice_message(response_language, "not_found"),
        "emotion_state": emotion_state.as_dict(),
        "detected_emotion": detected_emotion,
        "response_emotion": emotion_state.emotion,
        "response_tone": emotion_state.delivery,
        **_retrieval_diagnostics(retrieval_output),
    }


def _page_range_message(response_language: str, total_pages: int, invalid_pages: list[int]) -> str:
    invalid = ", ".join(map(str, invalid_pages))
    templates = {
        "hi": f"इस PDF में केवल {total_pages} पृष्ठ हैं। पृष्ठ {invalid} वर्तमान दस्तावेज़ में मौजूद नहीं हैं।",
        "kn": f"ಈ PDF ನಲ್ಲಿ ಕೇವಲ {total_pages} ಪುಟಗಳಿವೆ. ಪುಟ {invalid} ಪ್ರಸ್ತುತ ದಾಖಲೆಯಲ್ಲಿ ಇಲ್ಲ.",
        "ta": f"இந்த PDF-ல் {total_pages} பக்கங்கள் மட்டுமே உள்ளன. பக்கம் {invalid} தற்போதைய ஆவணத்தில் இல்லை.",
        "te": f"ఈ PDFలో {total_pages} పేజీలు మాత్రమే ఉన్నాయి. పేజీ {invalid} ప్రస్తుత పత్రంలో లేదు.",
        "mr": f"या PDF मध्ये फक्त {total_pages} पाने आहेत. पृष्ठ {invalid} सध्याच्या दस्तऐवजात नाही.",
    }
    return templates.get(
        response_language,
        f"This PDF contains only {total_pages} pages. Page(s) {invalid} are not present in the current document.",
    )


_CLARIFICATION_MESSAGES = {
    "en": "Could you clarify which topic, page, or part of the PDF you mean?",
    "hi": "कृपया स्पष्ट करें कि आप PDF के किस विषय, पृष्ठ या भाग की बात कर रहे हैं।",
    "kn": "ನೀವು PDF ನ ಯಾವ ವಿಷಯ, ಪುಟ ಅಥವಾ ಭಾಗವನ್ನು ಉಲ್ಲೇಖಿಸುತ್ತಿದ್ದೀರಿ ಎಂದು ಸ್ಪಷ್ಟಪಡಿಸಬಹುದೇ?",
    "ta": "PDF-இன் எந்தத் தலைப்பு, பக்கம் அல்லது பகுதியை நீங்கள் குறிப்பிடுகிறீர்கள் என்பதைத் தெளிவுபடுத்த முடியுமா?",
    "te": "మీరు PDFలో ఏ అంశం, పేజీ లేదా భాగాన్ని ఉద్దేశిస్తున్నారో స్పష్టీకరించగలరా?",
    "ml": "PDF-ലെ ഏത് വിഷയം, പേജ് അല്ലെങ്കിൽ ഭാഗമാണ് ഉദ്ദേശിക്കുന്നതെന്ന് വ്യക്തമാക്കാമോ?",
    "mr": "कृपया PDF मधील कोणता विषय, पृष्ठ किंवा भाग अभिप्रेत आहे ते स्पष्ट करा.",
    "gu": "તમે PDFના કયા વિષય, પાનું અથવા ભાગનો ઉલ્લેખ કરો છો તે સ્પષ્ટ કરશો?",
    "bn": "আপনি PDF-এর কোন বিষয়, পৃষ্ঠা বা অংশ বোঝাচ্ছেন তা কি স্পষ্ট করবেন?",
    "pa": "ਕਿਰਪਾ ਕਰਕੇ ਸਪਸ਼ਟ ਕਰੋ ਕਿ ਤੁਸੀਂ PDF ਦੇ ਕਿਹੜੇ ਵਿਸ਼ੇ, ਪੰਨੇ ਜਾਂ ਹਿੱਸੇ ਦੀ ਗੱਲ ਕਰ ਰਹੇ ਹੋ।",
    "ur": "براہِ کرم واضح کریں کہ آپ PDF کے کس موضوع، صفحے یا حصے کی بات کر رہے ہیں۔",
}


def _clarification_message(language: str) -> str:
    return _CLARIFICATION_MESSAGES.get(language, _CLARIFICATION_MESSAGES["en"])


def _response_question_type(intent_name: str) -> str:
    # Keep the established API labels stable while the classifier exposes the
    # richer intent vocabulary internally.
    return {
        "PAGE_QUERY": "PAGE_SPECIFIC_QUERY",
        "DOCUMENT_FOLLOWUP": "FOLLOW_UP_QUERY",
    }.get(intent_name, intent_name)


_translations = OrderedDict()
_translation_lock = Lock()


def _retrieval_copy(question, source_language, api_key, user_id, document):
    """Reuse successful search translations only for the same version and owner."""
    version = document.get("sha256")
    if not version:
        return _translate_query_for_retrieval(question, source_language, api_key)
    key = (user_id, document["active_doc_id"], version, source_language,
           sha256(question.encode()).digest())
    with _translation_lock:
        if key in _translations:
            _translations.move_to_end(key)
            return _translations[key]
    translated = _translate_query_for_retrieval(question, source_language, api_key)
    if translated:
        with _translation_lock:
            _translations[key] = translated
            if len(_translations) > 128:
                _translations.popitem(last=False)
    return translated


def _translate_query_for_retrieval(question: str, source_language: str, api_key: str) -> str | None:
    """Translate only a retrieval copy; the user's original question is retained."""
    if not source_language or source_language not in LANGUAGE_NAMES or not question.strip():
        return None
    prompt = output_instruction(source_language) + " " + (
        "Translate the following user question into {language} for document retrieval. "
        "Return only the translated question, with no explanation. Preserve names, numbers, "
        "page references, and quoted terms. Do not answer it.\n\nQuestion:\n{question}"
    ).format(language=LANGUAGE_NAMES[source_language], question=question.strip())
    try:
        llm = get_llm(api_key)
        if isinstance(llm, FallbackChatModel):
            def validate_translation(response):
                if not is_language_supported_text(response.content, source_language):
                    raise LLMProviderError("Wrong retrieval translation language.", category="wrong_language", retryable=True)
            llm = llm.bind(output_validator=validate_translation, generation_task="retrieval_translation", generation_language=source_language)
        response = llm.invoke(prompt)
        content = getattr(response, "content", "")
        if isinstance(content, list):
            content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
        translated = re.sub(r"^```(?:text)?\s*|\s*```$", "", str(content).strip(), flags=re.IGNORECASE).strip()
        return translated if translated and translated.lower() != question.strip().lower() else None
    except CancelledError:
        raise
    except Exception as exc:
        logger.warning("retrieval translation_failed language=%s category=%s", source_language, getattr(exc,"category",type(exc).__name__))
        # Retrieval must remain available when the optional fallback provider fails.
        return None


def _last_assistant_answer(context: str | None) -> str | None:
    """Read only the last persisted answer for voice continuation/repetition."""
    lines = [line.strip() for line in (context or "").splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("Assistant:"):
            answer = line.removeprefix("Assistant:").strip()
            if answer:
                return answer
    return None


def _no_document_voice_response(request: QueryRequest, intent=None, *, conversational_answer: str | None = None) -> dict:
    """Handle voice conversation before any document retrieval is possible."""
    if intent is not None and not intent.requires_retrieval:
        return _intent_response(request, intent, endpoint="/api/voice", conversational_answer=conversational_answer)
    kind = classify_voice_intent(request.question)
    intent_name = getattr(getattr(intent, "intent", None), "value", None)
    if intent_name == "GREETING" or kind == "greeting":
        answer = localized_voice_message(request.response_language, "greeting")
        status, question_type, confidence = "success", "CONVERSATIONAL", None
    elif intent_name == "GENERAL_CONVERSATION" or kind == "small_talk":
        answer = localized_voice_message(request.response_language, "no_document_small_talk")
        status, question_type, confidence = "success", "GENERAL_CONVERSATION", None
    elif intent_name == "APPLICATION_HELP" or kind == "application_help":
        answer = localized_voice_message(request.response_language, "application_help")
        status, question_type, confidence = "success", "APPLICATION_HELP", None
    else:
        answer = None
        status, question_type, confidence = "document_required", "DOCUMENT_QUERY", None
    return {
        "status": status,
        "active_document": None,
        "question": request.question,
        "question_type": question_type,
        "answer": answer,
        "confidence": confidence,
        "best_score": None,
        "average_score": None,
        "evidence": [],
        "retrieved_chunks": [],
        "evaluation": None,
        "message": answer or localized_voice_message(request.response_language, "document_required"),
    }


def _intent_response(request: QueryRequest, intent, *, endpoint: str, conversational_answer: str | None = None) -> dict:
    """Return a contract-compatible response for non-retrieval intents."""
    intent_name = intent.intent.value
    if intent_name == "GREETING":
        voice_kind = classify_voice_intent(request.question)
        response_kind = voice_kind if voice_kind in {"greeting", "small_talk"} else "greeting"
        return {
            "status": "success",
            "active_document": None,
            "question": request.question,
            "question_type": "CONVERSATIONAL" if endpoint == "/api/voice" else intent.intent.value,
            "answer": conversational_answer or localized_voice_message(request.response_language, response_kind),
            "confidence": None, "best_score": None, "average_score": None,
            "evidence": [], "retrieved_chunks": [], "evaluation": None,
            "message": (
                "Conversational response generated."
                if endpoint == "/api/voice"
                else localized_text_message(request.response_language, "conversation")
            ),
        }
    if intent_name in {"GENERAL_CONVERSATION", "CASUAL_CONVERSATION", "GENERAL_INFORMATION"}:
        response_question_type = "GENERAL_CONVERSATION" if endpoint == "/api/voice" and intent_name == "CASUAL_CONVERSATION" else intent_name
        return {
            "status": "success",
            "active_document": None,
            "question": request.question,
            "question_type": response_question_type,
            "answer": conversational_answer or localized_voice_message(request.response_language, "small_talk"),
            "confidence": None, "best_score": None, "average_score": None,
            "evidence": [], "retrieved_chunks": [], "evaluation": None,
            "message": "Conversational response generated.",
        }
    if intent_name == "AUDIO_CHECK":
        return {
            "status": "success", "active_document": None, "question": request.question,
            "question_type": intent_name, "answer": localized_voice_message(request.response_language, "audio_check"),
            "confidence": None, "best_score": None, "average_score": None,
            "evidence": [], "retrieved_chunks": [], "evaluation": None,
            "message": "Audio check response generated.",
        }
    if intent_name in {"ACKNOWLEDGMENT", "CONTINUE_RESPONSE", "REPEAT_RESPONSE", "WAIT_FOR_USER", "READY_TO_CONTINUE"}:
        previous = _last_assistant_answer(request.conversation_context)
        if intent_name == "REPEAT_RESPONSE" and previous:
            answer = previous
        elif intent_name == "CONTINUE_RESPONSE" and previous:
            answer = localized_voice_message(request.response_language, "continue_response")
        elif intent_name == "WAIT_FOR_USER":
            answer = localized_voice_message(request.response_language, "wait_for_user")
        elif intent_name == "READY_TO_CONTINUE":
            answer = localized_voice_message(request.response_language, "ready_to_continue")
        else:
            answer = localized_voice_message(request.response_language, "acknowledgment")
        return {
            "status": "success", "active_document": None, "question": request.question,
            "question_type": intent_name, "answer": answer,
            "confidence": None, "best_score": None, "average_score": None,
            "evidence": [], "retrieved_chunks": [], "evaluation": None,
            "message": "Conversational response generated.",
        }
    if intent_name in {"CLARIFY_RESPONSE", "DOCUMENT_CLARIFICATION", "AMBIGUOUS_QUERY"}:
        logger.info(
            "clarification decision: reason=classified_ambiguous intent=%s confidence=%s question_language=%s response_language=%s",
            intent_name, intent.confidence, request.query_language, request.response_language,
        )
        return {
            "status": "clarification_required", "active_document": None, "question": request.question,
            "question_type": intent_name, "answer": None,
            "confidence": None, "best_score": None, "average_score": None,
            "evidence": [], "retrieved_chunks": [], "evaluation": None,
            "message": _clarification_message(request.response_language),
        }
    if intent.intent.value in {"OUT_OF_SCOPE", "GENERAL_KNOWLEDGE", "CURRENT_INFORMATION", "UNRELATED_CONVERSATION"}:
        return {
            "status": "out_of_scope",
            "active_document": None,
            "question": request.question,
            "question_type": intent.intent.value,
            "answer": None,
            "confidence": None, "best_score": None, "average_score": None,
            "evidence": [], "retrieved_chunks": [], "evaluation": None,
            "message": localized_voice_message(request.response_language, "out_of_scope"),
        }
    if intent.intent.value == "APPLICATION_HELP":
        return {
            "status": "success",
            "active_document": None,
            "question": request.question,
            "question_type": intent.intent.value,
            "answer": localized_voice_message(request.response_language, "application_help"),
            "confidence": None, "best_score": None, "average_score": None,
            "evidence": [], "retrieved_chunks": [], "evaluation": None,
            "message": localized_voice_message(request.response_language, "application_help"),
        }
    return {
        "status": "clarification_required",
        "active_document": None,
        "question": request.question,
        "question_type": intent.intent.value,
        "answer": None,
        "confidence": None, "best_score": None, "average_score": None,
        "evidence": [], "retrieved_chunks": [], "evaluation": None,
        "message": _clarification_message(request.response_language),
    }


def _direct_page_retrieval_output(page_output: dict) -> dict:
    """Adapt exact-page results to the existing evaluated QA shape."""
    chunks = page_output.get("retrieved_chunks", [])
    return {
        "status": page_output.get("status", "error"),
        "active_document": page_output.get("active_document"),
        "confidence": "high" if chunks else "low",
        "best_score": 1.0 if chunks else None,
        "average_score": 1.0 if chunks else None,
        "retrieved_chunks": chunks,
        "evidence": page_output.get("evidence", []),
        "message": page_output.get("message", "Page retrieval failed."),
        "total_pages": page_output.get("total_pages"),
        "invalid_pages": page_output.get("invalid_pages", []),
        "dense_candidate_count": 0,
        "sparse_candidate_count": 0,
        "fused_candidate_count": len(chunks),
        "reranked_candidate_count": len(chunks),
        "retrieval_stage_timings": {},
        "reranker_enabled": False,
        "reranker_status": "not_run",
    }


def _document_identity(active):
    return tuple((active or {}).get(key) for key in ("active_doc_id", "active_filename", "sha256"))


def _annotate_generation_failure(function):
    @wraps(function)
    def run(request, *args, **kwargs):
        try:
            return function(request, *args, **kwargs)
        except LLMProviderError as exc:
            exc.response_language = request.response_language
            raise
    return run


@observed("qa.request")
@_annotate_generation_failure
def run_document_query(
    request: QueryRequest,
    current_user: User,
    *,
    endpoint: str = "/api/ask",
    dependencies: dict | None = None,
) -> dict:
    """Run the existing guarded, evaluated document QA pipeline.

    Routes for text and voice should call this function rather than creating
    separate retrieval or answer-generation implementations.
    """
    dependencies = dependencies or {}
    validate = dependencies.get("validate_question", validate_question)
    semantic_classify = dependencies.get(
        "classify_question_semantically",
        classify_question_semantically,
    )
    default_resolver = (
        resolve_configured_provider_api_key
        if endpoint in {"/api/ask", "/api/voice"}
        else resolve_authorized_api_key
    )
    resolve_api_key = dependencies.get("resolve_authorized_api_key", default_resolver)
    retrieve = dependencies.get("retrieve_relevant_chunks", retrieve_relevant_chunks)
    retrieve_pages_for_user = dependencies.get("retrieve_pages", retrieve_pages)
    classify = dependencies.get("classify_intent", classify_intent)
    get_active = dependencies.get("get_active_document", get_active_document)
    generate_answer = dependencies.get("generate_grounded_answer", generate_grounded_answer)
    evaluate = dependencies.get("evaluate_rag_response", evaluate_rag_response)
    persist_evaluation = dependencies.get("save_evaluation", save_evaluation)

    from fastapi import HTTPException

    # Text clients may omit the field when the selector is persisted on the
    # active document.  Resolve that persisted selection before validation so
    # the provider never silently falls back to English.  Voice keeps its
    # session/request language behavior unchanged.
    active_for_language = get_active(current_user.id) if endpoint != "/api/voice" else None
    requested_response_language = request.response_language or (
        (active_for_language or {}).get("response_language") if active_for_language else None
    ) or "en"
    try:
        request.response_language = validate_language(requested_response_language)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Input language is detected independently for diagnostics and downstream
    # routing. It never overrides the explicitly selected response language.
    with measure("qa.language_detection"):
        if endpoint != "/api/voice" or not request.query_language:
            request.query_language = detect_text_language(request.question)["language"]

    security_result = validate(request.question)
    if not security_result.is_safe:
        log_security_event(
            "input_guardrail_blocked",
            endpoint=endpoint,
            client_id=str(current_user.id),
            decision=security_result.decision.value,
            risk_score=security_result.risk_score,
            reasons=security_result.reasons,
        )
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Request blocked by security guardrail.",
                "question_type": "SECURITY_BLOCKED",
                "security": security_result.model_dump(),
            },
        )

    classify_parameters = inspect.signature(classify).parameters
    classify_kwargs = {}
    if "conversation_context" in classify_parameters:
        classify_kwargs["conversation_context"] = request.conversation_context
    if "response_language" in classify_parameters:
        classify_kwargs["response_language"] = request.response_language
    with measure("qa.intent_classification"):
        intent = classify(request.question, **classify_kwargs)
    voice_plan = None
    if endpoint == "/api/voice":
        active_document = get_active(current_user.id)
        if request.use_semantic_intent:
            started = time.perf_counter()
            with measure("qa.voice_plan"):
                voice_plan, intent, response = plan_turn(
                    request, intent, active_document, dependencies.get("voice_planner", semantic_plan)
                )
            logger.info("voice_plan act=%s duration_ms=%.1f", voice_plan.act, (time.perf_counter()-started)*1000)
            if response is not None:
                return response
            if active_document.get("source_path") and not document_artifacts_available(active_document, current_user.id)[0]:
                raise HTTPException(status_code=503, detail=phrase(request.response_language, "unavailable"))
        elif intent.intent in {IntentType.GENERAL_INFORMATION, IntentType.GENERAL_KNOWLEDGE, IntentType.CURRENT_INFORMATION, IntentType.UNRELATED_CONVERSATION, IntentType.OUT_OF_SCOPE}:
            return _intent_response(request, IntentClassification(IntentType.OUT_OF_SCOPE, intent.confidence, requires_retrieval=False, requires_evaluation=False), endpoint=endpoint)
        elif not active_document:
            return _no_document_voice_response(request, intent)
        elif not intent.requires_retrieval:
            return _intent_response(request, intent, endpoint=endpoint)

    api_key = resolve_api_key(
        user=current_user,
        access_password=request.access_password,
        user_openai_api_key=request.user_openai_api_key,
    )

    semantic_security_result = semantic_classify(
        question=request.question,
        api_key=api_key,
    )
    if not semantic_security_result.is_safe:
        log_security_event(
            "semantic_input_guardrail_blocked",
            endpoint=endpoint,
            client_id=str(current_user.id),
            decision=semantic_security_result.decision.value,
            risk_score=semantic_security_result.risk_score,
            reasons=semantic_security_result.reasons,
        )
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Request blocked by semantic security guardrail.",
                "question_type": "SECURITY_BLOCKED",
                "security": semantic_security_result.model_dump(),
            },
        )

    saved = request._saved_question
    hints = suggestion_evidence(current_user.id, active_for_language, saved) if saved else []
    if hints:
        intent = IntentClassification(IntentType.DOCUMENT_QUERY, 1.0)
    if not intent.requires_retrieval:
        return _intent_response(request, intent, endpoint=endpoint)

    with measure("qa.query_preprocessing"):
        query_text = ("Explain the following document topic: " + saved["canonical_question"]) if hints and saved.get("topic_id") else request.question
        retrieval_language = "original_document"
        resolved_pages: tuple[int, ...] = ()
        if intent.intent.value == "DOCUMENT_FOLLOWUP":
            resolved = resolve_follow_up(request.question, request.conversation_context)
            if resolved.ambiguous:
                return _intent_response(request, intent, endpoint=endpoint)
            query_text = resolved.query
            resolved_pages = resolved.page_numbers
        # Conversation context is retained for intent classification and
        # follow-up/page resolution, but standalone document retrieval must
        # receive only the current question. Historical answers can otherwise
        # dominate BM25/RRF and contaminate the active-document query.

    active_doc = get_active(current_user.id)
    active_doc_id = active_doc["active_doc_id"] if active_doc else None
    if endpoint != "/api/voice" and _document_identity(active_doc) != _document_identity(active_for_language):
        raise HTTPException(status_code=409, detail="Active document changed.")
    if request.document_id and active_doc_id != request.document_id:
        raise HTTPException(status_code=409, detail="Active document changed.")
    translation_failed = False
    if voice_plan:
        if active_doc_id != active_document.get("active_doc_id"):
            raise HTTPException(status_code=409, detail="Active document changed.")
        notify = retrieval_started.get()
        if notify:
            notify()
        retrieval_start = time.perf_counter()
    timing_fields = {
        "request_id": request.turn_id or f"query-{uuid4().hex}",
        "user_id": current_user.id,
        "document_id": active_doc_id,
    }
    if intent.intent.value == "PAGE_QUERY" or resolved_pages:
        with performance_context(**timing_fields):
            with measure("qa.direct_page_retrieval"):
                page_output = retrieve_pages_for_user(
                    intent.page_numbers or resolved_pages,
                    user_id=current_user.id,
                )
        retrieval_output = _direct_page_retrieval_output(page_output)
    else:
        with performance_context(**timing_fields):
            with measure("qa.retrieval_pipeline"):
                options = {}
                if hints and "query_variants" in inspect.signature(retrieve).parameters:
                    options["query_variants"] = [saved["canonical_question"]]
                retrieval_output = retrieve(query_text, user_id=current_user.id, **options)
                if hints:
                    # Only index contents become candidates. Every answer still passes
                    # the same evidence, safety and independent grounding checks.
                    ids = {c["chunk_id"] for c in hints}
                    others = [c for c in retrieval_output.get("retrieved_chunks", [])
                              if c.get("chunk_id") not in ids]
                    retrieval_output = dict(retrieval_output,
                        retrieved_chunks=(hints + others)[:FINAL_EVIDENCE_COUNT],
                        evidence=[], status="success", retrieval_strategy="verified_suggestion",
                        retrieval_query_language=detect_text_language(saved["canonical_question"])["language"])
                    retrieval_language = retrieval_output["retrieval_query_language"]
    # Multilingual E5 is the primary cross-lingual path. If it produces no
    # usable result for a different-script query, retry retrieval with a
    # controlled translation copy while preserving the original question for
    # intent, answer generation, citations, and persistence.
    if not (intent.intent.value == "PAGE_QUERY" or resolved_pages):
        source_language = (active_doc or {}).get("evidence_language") or (active_doc or {}).get("input_language")
        query_language = request.query_language
        suggestion = saved if hints else request.suggestion_provenance
        suggested_ids = {
            int(value) for value in (suggestion or {}).get("supporting_chunk_ids", [])
            if isinstance(value, int) or (isinstance(value, str) and value.isdigit())
        }
        suggestion_matches_document = bool(
            suggestion
            and suggestion.get("document_id") == (active_doc or {}).get("active_doc_id")
            and suggestion.get("answerability") in {None, "validated"}
            and suggested_ids
        )
        retrieved_ids = {
            int(chunk.get("chunk_id")) for chunk in retrieval_output.get("retrieved_chunks", [])
            if chunk.get("chunk_id") is not None
        }
        provenance_miss = suggestion_matches_document and not retrieved_ids.intersection(suggested_ids)
        logger.info(
            "suggestion retrieval continuity: present=%s document_match=%s supporting_chunk_count=%d retrieved_chunk_count=%d provenance_overlap=%s",
            bool(suggestion), suggestion_matches_document, len(suggested_ids), len(retrieved_ids),
            bool(retrieved_ids.intersection(suggested_ids)),
        )
        primary_unusable = (
            retrieval_output.get("status") != "success"
            or retrieval_output.get("confidence") == "low"
            or provenance_miss
        )
        needs_translation_variant = not hints and (
            primary_unusable or suggestion_matches_document or (
                retrieval_output.get("sparse_candidate_count") == 0 and
                retrieval_output.get("dense_candidate_count", 0) > FINAL_EVIDENCE_COUNT
            )
        )
        if needs_translation_variant and source_language in LANGUAGE_NAMES and query_language != source_language:
            with measure("qa.query_translation"):
                translated_query = _retrieval_copy(query_text, source_language, api_key, current_user.id, active_doc)
            translation_failed = not translated_query
            if translated_query:
                with performance_context(**timing_fields):
                    with measure("qa.cross_lingual_translation_retrieval"):
                        retrieve_parameters = inspect.signature(retrieve).parameters
                        if "query_variants" in retrieve_parameters or any(
                            parameter.kind is inspect.Parameter.VAR_KEYWORD
                            for parameter in retrieve_parameters.values()
                        ):
                            translated_output = retrieve(
                                query_text, user_id=current_user.id,
                                query_variants=[translated_query],
                            )
                        else:
                            translated_output = retrieve(translated_query, user_id=current_user.id)
                if translated_output.get("status") == "success" and translated_output.get("confidence") != "low":
                    translated_output["retrieval_strategy"] = "translated_fallback"
                    translated_output["original_query_language"] = query_language
                    translated_output["retrieval_query_language"] = source_language
                    retrieval_output = translated_output
                    retrieval_language = source_language

    logger.info(
        "retrieval decision: document_id=%s query_language=%s document_language=%s retrieval_language=%s intent=%s status=%s chunks=%s pages=%s scores=%s clarification=false",
        active_doc_id, request.query_language, (active_doc or {}).get("evidence_language"),
        retrieval_language, intent.intent.value, retrieval_output.get("status"),
        [chunk.get("chunk_id") for chunk in retrieval_output.get("retrieved_chunks", [])],
        [chunk.get("page_number") for chunk in retrieval_output.get("retrieved_chunks", [])],
        [chunk.get("score") for chunk in retrieval_output.get("retrieved_chunks", [])],
    )

    if _document_identity(get_active(current_user.id)) != _document_identity(active_doc):
        raise HTTPException(status_code=409, detail="Active document changed.")
    if voice_plan:
        logger.info("voice_retrieval duration_ms=%.1f", (time.perf_counter()-retrieval_start)*1000)
        if (retrieval_output.get("status") != "success" and not retrieval_output.get("invalid_pages")
                and retrieval_output.get("message") != "Answer not found in uploaded PDF."):
            raise HTTPException(status_code=503, detail=phrase(request.response_language, "unavailable"))
    if retrieval_output["status"] != "success":
        page_error_message = None
        if retrieval_output.get("invalid_pages") and retrieval_output.get("total_pages"):
            page_error_message = _page_range_message(
                request.response_language,
                retrieval_output["total_pages"],
                retrieval_output["invalid_pages"],
            )
        if endpoint == "/api/voice":
            return _unanswerable_response(
                retrieval_output, request.question,
                response_language=request.response_language,
                selected_emotion=request.selected_emotion,
                detected_emotion=request.detected_emotion,
                message=page_error_message or (failure_message(request.response_language,"translation_failure") if translation_failed else phrase(request.response_language,"missing") if voice_plan else None),
                failure_code="translation_failure" if translation_failed else "invalid_page" if page_error_message else "insufficient_evidence",
            )
        code = ("no_document" if not active_doc else "invalid_page" if page_error_message or intent.intent == IntentType.PAGE_QUERY else
                "retrieval_failure" if retrieval_output.get("message") != "Answer not found in uploaded PDF."
                else "translation_failure" if translation_failed else "insufficient_evidence")
        retrieval_output.update(failure_code=code, response_language=request.response_language)
        if page_error_message:
            retrieval_output["message"] = page_error_message
        elif code in {"retrieval_failure", "translation_failure"}:
            retrieval_output["message"] = failure_message(request.response_language, code)
        elif request.response_language != "en":
            retrieval_output["message"] = localized_voice_message(
                request.response_language, "not_found" if active_doc else "document_required"
            )
        retrieval_output["question"] = request.question
        retrieval_output["question_type"] = intent.intent.value
        retrieval_output["answer"] = None
        retrieval_output["evidence"] = retrieval_output.get("evidence", [])
        retrieval_output["retrieved_chunks"] = retrieval_output.get("retrieved_chunks", [])
        retrieval_output["evaluation"] = None
        return retrieval_output

    if retrieval_output["confidence"] == "low" and not hints:
        return _unanswerable_response(
            retrieval_output, request.question,
            failure_code="translation_failure" if translation_failed else "insufficient_evidence",
            message=failure_message(request.response_language, "translation_failure") if translation_failed else phrase(request.response_language,"missing") if voice_plan else None,
            response_language=request.response_language,
            selected_emotion=request.selected_emotion,
            detected_emotion=request.detected_emotion,
        )

    retrieved_chunks = retrieval_output["retrieved_chunks"]
    evidence = retrieval_output.get("evidence", [])
    if not evidence:
        seen_pages = set()
        for chunk in retrieved_chunks:
            page_number = chunk["page_number"]
            if page_number in seen_pages:
                continue
            seen_pages.add(page_number)
            evidence.append({
                "chunk_id": chunk.get("chunk_id"), "page_number": page_number, "snippet": chunk["text"][:250],
                "image_path": f"/api/page-images/{active_doc_id}/page_{page_number}.png",
            })

    evaluations = {}

    def evaluate_candidate(candidate):
        with measure("qa.grounding_and_citation_validation"):
            return evaluate(
                question=query_text, answer=candidate, retrieved_chunks=retrieved_chunks,
                evidence=evidence, api_key=api_key, use_llm_judges=True,
            )

    def validate_grounding(candidate):
        # Suspicious evidence always follows the existing human-review gate.
        if inspect_retrieved_chunks(retrieved_chunks)["is_suspicious"]:
            return
        try:
            evaluation = evaluate_candidate(candidate)
        except Exception:
            raise LLMProviderError("The answer evaluation service is unavailable.", category="evaluation_unavailable") from None
        ground = evaluation.grounding
        passed = ground >= evaluation_config()["critical_grounding_threshold"]
        logger.info("qa candidate_grounding request_id=%s validation=%s", timing_fields["request_id"], passed)
        if not passed:
            raise LLMProviderError("Generated answer failed grounding validation.", category="invalid_grounding", retryable=True)
        evaluations[candidate] = evaluation

    answer_kwargs = {
        "question": query_text,
        "retrieved_chunks": retrieved_chunks,
        "api_key": api_key,
    }
    # The selected text response language is always explicit at the answer
    # boundary, including follow-ups and requests with no supplied context.
    # Keep compatibility with older injected answer adapters that only accept
    # the original three arguments.
    answer_parameters = inspect.signature(generate_answer).parameters
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in answer_parameters.values()
    )
    if accepts_kwargs or "response_language" in answer_parameters:
        answer_kwargs["response_language"] = request.response_language
    if accepts_kwargs or "response_length" in answer_parameters:
        answer_kwargs["response_length"] = request.response_length
    if accepts_kwargs or "conversation_context" in answer_parameters:
        answer_kwargs["conversation_context"] = request.conversation_context
    if accepts_kwargs or "response_tone" in answer_parameters:
        answer_kwargs["response_tone"] = request.response_tone
    optional_language_args = {
        "original_question": request.question,
        "query_language": request.query_language,
        "document_language": (active_doc or {}).get("evidence_language") or (active_doc or {}).get("input_language"),
        "retrieval_language": retrieval_language,
        "detected_emotion": request.detected_emotion,
        "emotion_confidence": request.emotion_confidence,
        "response_tone": request.response_tone,
        "grounding_validator": validate_grounding,
        **({"voice_act": voice_plan.act} if voice_plan else {}),
    }
    for name, value in optional_language_args.items():
        if accepts_kwargs or name in answer_parameters:
            answer_kwargs[name] = value
    with performance_context(**timing_fields):
        with measure("qa.answer_generation"):
            final_answer = generate_answer(**answer_kwargs)
    if not final_answer or final_answer.strip() == "Answer not found in uploaded PDF.":
        return _unanswerable_response(
            retrieval_output,
            request.question,
            confidence="low",
            response_language=request.response_language,
            failure_code="translation_failure" if translation_failed else "out_of_document",
            message=failure_message(request.response_language, "translation_failure") if translation_failed else
                    phrase(request.response_language, "missing") if voice_plan else None,
            selected_emotion=request.selected_emotion,
            detected_emotion=request.detected_emotion,
        )
    if endpoint != "/api/voice" and not is_language_supported_text(
        final_answer, request.response_language
    ):
        return _unanswerable_response(
            retrieval_output,
            request.question,
            failure_code="wrong_language",
            message=failure_message(request.response_language,"wrong_language"),
            confidence="low",
            response_language=request.response_language,
            selected_emotion=request.selected_emotion,
            detected_emotion=request.detected_emotion,
        )

    with performance_context(**timing_fields):
        evaluation = evaluations.get(final_answer) or evaluate_candidate(final_answer)
    evaluation.user_id = current_user.id
    persist_evaluation(evaluation, user_id=current_user.id)

    if evaluation.decision == EvaluationDecision.HUMAN_REVIEW:
        response_status = "human_review_required"
        response_answer = None
        response_question_type = "HUMAN_REVIEW_REQUIRED"
        response_message = localized_voice_message(request.response_language, "human_review") if endpoint == "/api/voice" else localized_text_message(request.response_language, "human_review")
    elif evaluation.decision == EvaluationDecision.REVIEW_RECOMMENDED:
        response_status = "review_recommended"
        response_answer = final_answer
        response_question_type = (
            _response_question_type(intent.intent.value)
            if intent.intent.value != "DOCUMENT_QUERY"
            else "DOCUMENT" if hints else classify_question(retrieval_output["confidence"])
        )
        response_message = (
            "Answer generated, but additional human review is recommended."
            if endpoint == "/api/voice"
            else localized_text_message(request.response_language, "review")
        )
    elif evaluation.decision == EvaluationDecision.AUTO_APPROVE:
        response_status = "success"
        response_answer = final_answer
        response_question_type = (
            _response_question_type(intent.intent.value)
            if intent.intent.value != "DOCUMENT_QUERY"
            else "DOCUMENT" if hints else classify_question(retrieval_output["confidence"])
        )
        response_message = (
            "Answer generated successfully."
            if endpoint == "/api/voice"
            else localized_text_message(request.response_language, "success")
        )
    else:
        response_status = "human_review_required"
        response_answer = None
        response_question_type = "HUMAN_REVIEW_REQUIRED"
        response_message = (
            "An unrecognized evaluation decision was returned. Human review is required."
            if endpoint == "/api/voice"
            else localized_text_message(request.response_language, "unknown")
        )

    if _document_identity(get_active(current_user.id)) != _document_identity(active_doc):
        raise HTTPException(status_code=409, detail="Active document changed.")
    if voice_plan and voice_plan.greeting and response_answer:
        response_answer = phrase(request.response_language, "hello") + " " + response_answer
    emotion_state = choose_emotion(
        intent=response_question_type,
        evidence_count=len(evidence),
        confidence=getattr(evaluation, "overall_confidence", None),
        selected_emotion=request.selected_emotion,
    )

    return {
        "status": response_status,
        **({"suggestion_status": "verified"} if hints else {}),
        "failure_code": "grounding_review" if response_status == "human_review_required" else None,
        "active_document": retrieval_output["active_document"],
        "document_id": active_doc_id,
        "question": request.question,
        "question_type": response_question_type,
        "answer": response_answer,
        "confidence": retrieval_output["confidence"],
        "best_score": retrieval_output["best_score"],
        "average_score": retrieval_output["average_score"],
        "evidence": evidence,
        "retrieved_chunks": retrieved_chunks,
        "evaluation": evaluation.model_dump(),
        "message": response_message,
        "document_language": (active_doc or {}).get("evidence_language") or (active_doc or {}).get("input_language"),
        "query_language": request.query_language,
        "retrieval_language": retrieval_language,
        "response_language": request.response_language,
        "emotion_state": emotion_state.as_dict(),
        "detected_emotion": request.detected_emotion,
        "response_emotion": emotion_state.emotion,
        "response_tone": request.response_tone if voice_plan else emotion_state.delivery,
        "voice_act": voice_plan.act if voice_plan else None,
        "retrieval_strategy": retrieval_output.get("retrieval_strategy", "direct_multilingual"),
        "retrieval_query_language": retrieval_output.get("retrieval_query_language", request.query_language),
        **_retrieval_diagnostics(retrieval_output),
    }
