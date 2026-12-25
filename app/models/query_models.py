from pydantic import BaseModel, Field, PrivateAttr
from typing import List, Optional, Literal

from app.models.evaluation_models import (
    EvaluationDecision,
    EvaluationResult,
    FeedbackCategory,
)


class QueryRequest(BaseModel):
    question: str
    document_id: Optional[str] = None
    _voice_document_state: str | None = PrivateAttr(default=None)
    _voice_override: str | None = PrivateAttr(default=None)
    _saved_question: dict | None = PrivateAttr(default=None)
    access_password: Optional[str] = ""
    user_openai_api_key: Optional[str] = ""
    query_language: Optional[str] = None
    response_language: Optional[str] = None
    response_length: Literal["short", "medium", "large"] = "medium"
    retrieval_strategy: Optional[str] = None
    retrieval_query_language: Optional[str] = None
    conversation_id: Optional[str] = None
    conversation_context: Optional[str] = None
    turn_id: Optional[str] = None
    # Internal voice-only switch. It is disabled for ordinary HTTP text
    # queries and keeps deterministic test/adaptor callers backwards
    # compatible while enabling semantic routing on the live voice path.
    use_semantic_intent: bool = False
    suggestion_provenance: Optional[dict] = None
    detected_emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    response_tone: Optional[str] = None
    selected_emotion: Optional[str] = None


class RetrievedChunk(BaseModel):
    chunk_id: int
    file_name: str
    page_number: int
    text: str
    score: float

    # Document and paragraph metadata
    doc_id: Optional[str] = None
    source: Optional[str] = None
    page_chunk_id: Optional[int] = None
    paragraph_ids: Optional[List[int]] = None

    # Character offsets in the original extracted page text
    start_char: Optional[int] = None
    end_char: Optional[int] = None

    # Language/script metadata
    page_language: Optional[str] = None
    page_language_confidence: Optional[float] = None
    language: Optional[str] = None
    language_confidence: Optional[float] = None


class HumanReviewRequest(BaseModel):
    decision: EvaluationDecision
    feedback_category: Optional[FeedbackCategory] = None
    feedback_text: Optional[str] = None
    corrected_answer: Optional[str] = None


class AnswerEvaluationRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    answer_id: int = Field(gt=0)
    access_password: Optional[str] = ""
    user_openai_api_key: Optional[str] = ""


class AnswerFeedbackRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    answer_id: int = Field(gt=0)
    helpful: bool


class QueryResponse(BaseModel):
    failure_code: Optional[str] = None
    retrieval_strategy: Optional[str] = None
    retrieval_query_language: Optional[str] = None
    suggestion_status: Optional[str] = None
    status: str
    active_document: Optional[str]
    document_id: Optional[str] = None
    question: str
    question_type: str
    answer: Optional[str]
    confidence: Optional[str]
    best_score: Optional[float]
    average_score: Optional[float]
    evidence: list
    retrieved_chunks: List[RetrievedChunk]
    evaluation: Optional[EvaluationResult] = None
    dense_candidate_count: Optional[int] = None
    sparse_candidate_count: Optional[int] = None
    fused_candidate_count: Optional[int] = None
    reranked_candidate_count: Optional[int] = None
    retrieval_stage_timings: Optional[dict] = None
    reranker_enabled: Optional[bool] = None
    reranker_status: Optional[str] = None
    message: str
    conversation_id: Optional[str] = None
    document_language: Optional[str] = None
    query_language: Optional[str] = None
    retrieval_language: Optional[str] = None
    response_language: Optional[str] = None
    answer_id: Optional[int] = None
    detected_emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    response_tone: Optional[str] = None
