"""Opt-in paid Stage 3 blocker test through the actual document routes.

Run from the repo root with .venv/bin/python evaluation/run_stage3_blocker.py.
Use --case NAME to run just one case in a new isolated runtime.
No speech API calls are made.
"""

import argparse
from dataclasses import asdict
import functools
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

os.environ.update(LLM_MAX_RETRIES="0", RERANKER_ENABLED="false")

from run_stage3 import runtime

import fitz
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from app.api.routes import document_intelligence as panels, query
from app.core.database import engine, init_db, SessionLocal
from app.models.auth_models import User
from app.models.document_intelligence_models import DocumentLanguageRequest
from app.models.query_models import QueryRequest, QueryResponse
from app.services import llm_service
from app.services.document_registry_service import save_active_document
from app.services.language_detection_service import detect_text_language
from app.services.language_registry import is_language_supported_text
from app.services.vector_store_service import create_and_save_vectorstore, STORAGE_DIR

CASES = [
    ("mr-hi-time", "कार्यशाळा कधी सुरू होते?", "hi", "09:17"),
    ("mr-hi-room", "कार्यशाळा कुठे होणार आहे?", "hi", "Room Two"),
    ("mr-hi-id", "कार्यशाळेसाठी मला काय आणावे लागेल?", "hi", "photo identification"),
    ("hi-mr", "कार्यशाला कब शुरू होती है?", "mr", "09:17"),
    ("mr-en", "कार्यशाळा कधी सुरू होते?", "en", "09:17"),
    ("hi-kn", "प्रतिभागियों को क्या लाना चाहिए?", "kn", "photo identification"),
    ("kn-hi", "ಕಾರ್ಯಾಗಾರ ಯಾವಾಗ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ?", "hi", "09:17"),
    ("pa-hi", "ਵਰਕਸ਼ਾਪ ਕਦੋਂ ਸ਼ੁਰੂ ਹੁੰਦੀ ਹੈ?", "hi", "09:17"),
    ("en-ur", "When does the workshop start?", "ur", "09:17"),
    ("ml-pa-suggestion", "", "pa", "09:17"),
    ("followup", "Where does it take place?", "hi", "Room Two"),
]
PANEL_CASES = [("summary", "hi"), ("topics", "mr")]
events = []
retrieval_calls = []
generation_calls = []

llm_service.record_provider_metadata = lambda metadata: events.append(asdict(metadata))


def trace_synthetic_provider_calls():
    """Inspect synthetic requests without headers, URL credentials, or API keys."""
    path = runtime / "synthetic_provider_trace.jsonl"
    original_payload = ChatOpenAI._get_request_payload
    original_generate = ChatOpenAI._generate

    def append(item):
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")

    def payload(self, *args, **kwargs):
        result = original_payload(self, *args, **kwargs)
        append(
            {
                "kind": "request",
                "model": result.get("model"),
                "messages": result.get("messages"),
            }
        )
        return result

    def generate(self, *args, **kwargs):
        try:
            result = original_generate(self, *args, **kwargs)
            append(
                {
                    "kind": "response",
                    "model": self.model_name,
                    "content": result.generations[0].message.content,
                }
            )
            return result
        except Exception as exc:
            append(
                {
                    "kind": "provider_failure",
                    "model": self.model_name,
                    "error": type(exc).__name__,
                    "status": getattr(exc, "status_code", None),
                }
            )
            raise

    ChatOpenAI._get_request_payload = payload
    ChatOpenAI._generate = generate


def capture_calls(name, target, captured):
    original = getattr(target, name)

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        start = time.monotonic()
        try:
            return original(*args, **kwargs)
        finally:
            captured.append(round((time.monotonic() - start) * 1000))

    setattr(target, name, wrapped)


def write_result(result):
    with (runtime / "blocker_results.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(result, ensure_ascii=False, default=str), flush=True)


def record_case(name, question, target, expected, user, db, previous_id):
    start = time.monotonic()
    events.clear()
    retrieval_calls.clear()
    generation_calls.clear()
    result = dict(
        case=name, question=question, requested_language=target, expected=expected
    )
    try:
        request = QueryRequest(
            question=question or "placeholder",
            document_id="stage3-blocker",
            response_language=target,
            response_length="short",
        )
        if name == "ml-pa-suggestion":
            panel = panels.document_questions(
                DocumentLanguageRequest(
                    document_id="stage3-blocker",
                    response_language="ml",
                    response_length="short",
                ),
                user,
                db,
            )
            item = next(
                (
                    item
                    for item in panel["questions"]
                    if "when" in item.get("canonical_question", "").lower()
                    or "time" in item.get("canonical_question", "").lower()
                ),
                None,
            )
            if not item:
                raise ValueError("No grounded time question")
            result["question"] = request.question = item["question"]
            result["canonical_question"] = item["canonical_question"]
            result["source_questions"] = panel["questions"]
            request.conversation_id = panel["conversation_id"]
            request.suggestion_provenance = {"question_id": item["question_id"]}
        elif name == "followup":
            if not previous_id:
                raise ValueError("No prior conversation")
            request.conversation_id = previous_id
        response = QueryResponse.model_validate(query.ask_question(request, user, db))
        answer = response.answer or ""
        eval_data = response.evaluation
        result.update(
            status=response.status,
            answer=response.answer,
            query_language=response.query_language,
            output_language=detect_text_language(answer)["language"],
            language_valid=bool(answer and is_language_supported_text(answer, target)),
            question_type=response.question_type,
            suggestion_status=response.suggestion_status,
            citations=[
                {
                    "page_number": item.get("page_number"),
                    "chunk_id": item.get("chunk_id"),
                }
                for item in response.evidence
            ],
            grounding=eval_data.grounding if eval_data else None,
            correctness=eval_data.answer_correctness if eval_data else None,
            citation_quality=eval_data.citation_quality if eval_data else None,
            conversation_id=response.conversation_id,
        )
        if name == "mr-hi-time" and response.answer:
            previous_id = response.conversation_id
    except Exception as exc:
        result.update(
            status="error",
            error=type(exc).__name__,
            category=getattr(exc, "category", None),
            http_status=getattr(exc, "status_code", None),
            detail=getattr(exc, "detail", None),
        )
    result.update(
        total_ms=round((time.monotonic() - start) * 1000),
        retrieval_ms=retrieval_calls.copy(),
        generation_ms=generation_calls.copy(),
        providers=events.copy(),
    )
    write_result(result)
    return previous_id


def record_panel(kind, target, user, db):
    events.clear()
    started = time.monotonic()
    result = dict(case=kind, requested_language=target)
    try:
        fn = panels.document_summary if kind == "summary" else panels.document_topics
        value = fn(
            DocumentLanguageRequest(
                document_id="stage3-blocker",
                response_language=target,
                response_length="short",
            ),
            user,
            db,
        )
        result.update(status=value.get("status"), output=value)
    except Exception as exc:
        result.update(
            status="error",
            error=type(exc).__name__,
            category=getattr(exc, "category", None),
            http_status=getattr(exc, "status_code", None),
            detail=getattr(exc, "detail", None),
        )
    result.update(
        total_ms=round((time.monotonic() - started) * 1000), providers=events.copy()
    )
    write_result(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        action="append",
        choices=[case[0] for case in CASES] + [case[0] for case in PANEL_CASES],
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Save synthetic provider messages and responses to temporary storage",
    )
    args = parser.parse_args()
    if args.trace:
        trace_synthetic_provider_calls()
    assert Path(STORAGE_DIR).resolve().parent == runtime
    assert Path(engine.url.database).resolve().parent == runtime
    init_db()
    path = runtime / "workshop.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (40, 90),
            "The training workshop starts at 09:17 in Room Two.\nAttendees must bring photo identification.",
        )
        path.write_bytes(pdf.tobytes())
    with fitz.open(path) as pdf:
        text = pdf[0].get_text()
    assert "09:17" in text and "photo identification" in text
    with SessionLocal() as db:
        user = User(email=f"{uuid.uuid4()}@example.org", is_active=True)
        db.add(user)
        db.commit()
        create_and_save_vectorstore(
            [
                Document(
                    page_content=text,
                    metadata=dict(
                        doc_id="stage3-blocker",
                        file_name=path.name,
                        page_number=1,
                        chunk_id=37,
                    ),
                )
            ],
            user.id,
            "stage3-blocker",
        )
        save_active_document(
            "stage3-blocker",
            path.name,
            user.id,
            evidence_language="en",
            response_language="en",
            total_pages=1,
            source_path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        capture_calls("retrieve_relevant_chunks", query, retrieval_calls)
        capture_calls("generate_grounded_answer", query, generation_calls)
        previous_id = None
        requested = set(
            args.case or [case[0] for case in CASES] + [case[0] for case in PANEL_CASES]
        )
        if "followup" in requested:
            requested.add("mr-hi-time")
        for name, question, target, expected in CASES:
            if name in requested:
                previous_id = record_case(
                    name, question, target, expected, user, db, previous_id
                )
                time.sleep(1)
        for kind, target in PANEL_CASES:
            if kind in requested:
                record_panel(kind, target, user, db)


if __name__ == "__main__":
    main()
