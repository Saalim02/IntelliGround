"""Opt-in paid panel verification; fresh database, PDF and indexes."""

import time
import json
import hashlib
import uuid
from pathlib import Path
from run_stage3_blocker import (
    runtime,
    events,
    panels,
    query,
    init_db,
    SessionLocal,
    User,
    fitz,
    Document,
    create_and_save_vectorstore,
    save_active_document,
    DocumentLanguageRequest,
    QueryRequest,
    QueryResponse,
    write_result,
    STORAGE_DIR,
    engine,
)
from app.services.language_registry import LANGUAGE_REGISTRY, is_language_supported_text
from app.services.security.semantic_guardrail import classify_question_semantically
import os

assert Path(STORAGE_DIR).resolve().parent == runtime
assert Path(engine.url.database).resolve().parent == runtime
init_db()
path = runtime / "stage4.pdf"
with fitz.open() as pdf:
    for text in (
        "The training workshop starts at 09:17 in Room Two.",
        "Attendees must bring photo identification.",
        "The workshop concludes at 16:30.",
    ):
        pdf.new_page().insert_text((40, 90), text)
    path.write_bytes(pdf.tobytes())
with SessionLocal() as db:
    user = User(email=f"{uuid.uuid4()}@example.org", is_active=True)
    db.add(user)
    db.commit()
    with fitz.open(path) as pdf:
        docs = [
            Document(
                page_content=p.get_text(),
                metadata=dict(
                    doc_id="stage4", file_name=path.name, page_number=i, chunk_id=36 + i
                ),
            )
            for i, p in enumerate(pdf, 1)
        ]
    create_and_save_vectorstore(docs, user.id, "stage4")
    save_active_document(
        "stage4",
        path.name,
        user.id,
        evidence_language="en",
        source_path=str(path),
        total_pages=3,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    for lang in (
        os.getenv("STAGE4_LANGUAGES", "").split(",")
        if os.getenv("STAGE4_LANGUAGES")
        else LANGUAGE_REGISTRY
    ):
        for kind, fn in (
            ("summary_topics", panels.document_summary),
            ("questions", panels.document_questions),
        ):
            if os.getenv("STAGE4_SUMMARY_ONLY") and kind == "questions":
                continue
            events.clear()
            t = time.monotonic()
            result = dict(case=kind, language=lang)
            try:
                out = fn(
                    DocumentLanguageRequest(
                        document_id="stage4",
                        response_language=lang,
                        response_length="short",
                    ),
                    user,
                    db,
                )
                result.update(status=out.get("status"), output=out)
                if lang == "ml" and kind == "summary_topics" and out.get("topics"):
                    item = out["topics"][0]
                    start = time.monotonic()
                    try:
                        ans = QueryResponse.model_validate(
                            query.ask_question(
                                QueryRequest(
                                    question=item["title"],
                                    response_language="kn",
                                    document_id="stage4",
                                    conversation_id=out["conversation_id"],
                                    suggestion_provenance={
                                        "question_id": item["question_id"]
                                    },
                                ),
                                user,
                                db,
                            )
                        )
                        write_result(
                            dict(
                                case="topic_explanation",
                                status=ans.status,
                                answer=ans.answer,
                                citations=ans.evidence,
                                grounding=ans.evaluation.grounding
                                if ans.evaluation
                                else None,
                                provenance=ans.suggestion_status,
                                ms=round((time.monotonic() - start) * 1000),
                            )
                        )
                    except Exception as exc:
                        write_result(
                            dict(
                                case="topic_explanation",
                                status="error",
                                category=getattr(exc, "category", None),
                                error=type(exc).__name__,
                            )
                        )
                if lang == "ml" and kind == "questions" and out.get("questions"):
                    item = out["questions"][0]
                    start = time.monotonic()
                    try:
                        ans = QueryResponse.model_validate(
                            query.ask_question(
                                QueryRequest(
                                    question=item["question"],
                                    response_language="pa",
                                    document_id="stage4",
                                    conversation_id=out["conversation_id"],
                                    suggestion_provenance={
                                        "question_id": item["question_id"]
                                    },
                                ),
                                user,
                                db,
                            )
                        )
                        write_result(
                            dict(
                                case="question_answer",
                                status=ans.status,
                                answer=ans.answer,
                                citations=ans.evidence,
                                grounding=ans.evaluation.grounding
                                if ans.evaluation
                                else None,
                                provenance=ans.suggestion_status,
                                ms=round((time.monotonic() - start) * 1000),
                            )
                        )
                    except Exception as exc:
                        write_result(
                            dict(
                                case="question_answer",
                                status="error",
                                category=getattr(exc, "category", None),
                                error=type(exc).__name__,
                            )
                        )
            except Exception as exc:
                result.update(
                    status="error",
                    error=type(exc).__name__,
                    category=getattr(exc.__cause__, "category", None),
                )
            result.update(
                ms=round((time.monotonic() - t) * 1000), providers=events.copy()
            )
            write_result(result)
    for q in (
        ()
        if os.getenv("STAGE4_SUMMARY_ONLY") or os.getenv("STAGE4_LANGUAGES")
        else (
            "कार्यशाळा कोणत्या खोलीत आहे?",
            "कार्यशाला किस कमरे में है?",
            "ಕಾರ್ಯಾಗಾರ ಯಾವ ಕೊಠಡಿಯಲ್ಲಿದೆ?",
        )
    ):
        t = time.monotonic()
        try:
            out = classify_question_semantically(q, os.getenv("OPENAI_API_KEY", ""))
            write_result(
                dict(
                    case="security",
                    question=q,
                    status=out.decision.value,
                    ms=round((time.monotonic() - t) * 1000),
                )
            )
        except Exception as exc:
            write_result(
                dict(case="security", status="error", error=type(exc).__name__)
            )
