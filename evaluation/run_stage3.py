"""Opt-in paid smoke evaluation using synthetic evidence and public audio.
Run from repository root: .venv/bin/python evaluation/run_stage3.py
Results and audio are saved outside the repository in a fresh temporary directory.
"""

import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
runtime = Path(tempfile.mkdtemp(prefix="intelliground-stage3-"))
os.environ.update(
    INTELLIGROUND_STORAGE_DIR=str(runtime / "storage"),
    INTELLIGROUND_LOG_DIR=str(runtime / "logs"),
    DATABASE_URL=f"sqlite:///{runtime / 'test.db'}",
    LANGSMITH_TRACING="false",
    HF_HUB_OFFLINE="1",
    OMP_NUM_THREADS="2",
)
logging.disable(logging.CRITICAL)
print(runtime, flush=True)

from app.services import llm_service
from app.services.answer_service import generate_grounded_answer
from app.services.document_intelligence_service import (
    generate_document_questions,
    generate_document_summary,
    generate_document_topics,
)
from app.services.evaluation.grounding_judge import evaluate_grounding_with_llm
from app.services.language_registry import (
    GNANI_VOICE_LANGUAGE_CODES,
    is_language_supported_text,
)
from app.services.language_detection_service import detect_voice_language
from app.services.gnani_prisma_service import transcribe_audio
from app.services.gnani_timbre_service import synthesize_speech
from app.services.voice_phrases import phrase
from app.services.vector_store_service import create_and_save_vectorstore
from app.services.document_registry_service import save_active_document
from langchain_core.documents import Document

fact = "The training workshop starts at 09:17 in Room Two. Attendees must bring photo identification."
chunk = dict(
    text=fact,
    chunk_id=37,
    page_number=1,
    file_name="fixture.pdf",
    doc_id="stage3",
    score=0.9,
)
provider_events = []
llm_service.record_provider_metadata = lambda meta: provider_events.append(
    dict(
        provider=meta.provider,
        fallback=meta.fallback_triggered,
        reason=meta.fallback_reason,
        ms=meta.duration_ms,
    )
)


def record(name, result):
    with (runtime / (name + ".jsonl")).open("a") as f:
        f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
    print(name, result.get("language"), result.get("status"), flush=True)


def text_cases():
    create_and_save_vectorstore(
        [
            Document(
                page_content=fact,
                metadata={k: v for k, v in chunk.items() if k not in {"text", "score"}},
            )
        ],
        1,
        "stage3",
    )
    save_active_document(
        "stage3", "fixture.pdf", 1, evidence_language="en", sha256="synthetic-stage3"
    )
    cases = json.loads((ROOT / "evaluation/stage3_cases.json").read_text())
    selected = None
    for case in cases:
        code, kind, question = case["language"], case["kind"], case["question"]
        provider_events.clear()
        start = time.monotonic()
        result = dict(case)
        try:
            if kind in {"questions", "summary", "topics"}:
                fn = {
                    "questions": generate_document_questions,
                    "summary": generate_document_summary,
                    "topics": generate_document_topics,
                }[kind]
                panel = fn(1, "", response_language=code, response_length="short")
                result.update(output=panel, status=panel.get("status"))
                if kind == "questions":
                    selected = next(
                        (
                            q
                            for q in panel["questions"]
                            if "when" in q.get("canonical_question", "").lower()
                        ),
                        None,
                    )
            else:
                if kind == "suggested" and selected:
                    question = selected["question"]
                    result["selected_question"] = selected
                context = (
                    "User: Tell me about the workshop.\nAssistant: The workshop begins at 09:17.\nAssistant evidence pages: 1"
                    if kind == "followup"
                    else None
                )
                answer = generate_grounded_answer(
                    question,
                    [chunk],
                    "",
                    response_language=code,
                    conversation_context=context,
                    response_length="short",
                )
                refused = answer.strip() == "Answer not found in uploaded PDF."
                result.update(
                    output=answer,
                    language_check=is_language_supported_text(answer, code),
                    status="success",
                    refused=refused,
                )
                if not refused:
                    judge = evaluate_grounding_with_llm(
                        question, answer, [chunk], os.getenv("OPENAI_API_KEY", "")
                    )
                    result["grounding"] = judge.model_dump()
        except Exception as exc:
            result.update(
                status="error",
                error=type(exc).__name__,
                category=getattr(exc, "category", None),
            )
        result.update(
            ms=round((time.monotonic() - start) * 1000),
            providers=provider_events.copy(),
        )
        record("text", result)


def voice_cases():
    previous = "en"
    for code in GNANI_VOICE_LANGUAGE_CODES:
        result = {"language": code}
        try:
            with urlopen(
                f"https://docs.gnani.ai/audio/samples/{code}-IN.wav", timeout=20
            ) as response:
                audio = response.read(2_000_000)
            start = time.monotonic()
            transcription = transcribe_audio(
                audio,
                filename=f"{code}-IN.wav",
                content_type="audio/wav",
                language="auto",
            )
            detection = detect_voice_language(
                transcription["transcript"],
                previous,
                transcription.get("detected_language_code"),
            )
            result.update(
                transcription=transcription["transcript"],
                locale=transcription.get("detected_language_code"),
                resolved=detection["language"],
                stt_ms=round((time.monotonic() - start) * 1000),
            )
            previous = detection["language"]
            if previous not in GNANI_VOICE_LANGUAGE_CODES:
                raise ValueError("unsupported")
            start = time.monotonic()
            spoken = phrase(previous, "hello") + " " + phrase(previous, "casual")
            output, mime = synthesize_speech(spoken, language=previous)
            (runtime / f"{code}-response.wav").write_bytes(output)
            result.update(
                status="success",
                audio_bytes=len(output),
                tts_ms=round((time.monotonic() - start) * 1000),
                mime=mime,
                reply=spoken,
            )
        except Exception as exc:
            result.update(
                status="error",
                error=type(exc).__name__,
                category=getattr(exc, "category", None),
            )
        record("voice", result)


if __name__ == "__main__":
    if "--voice-only" not in sys.argv:
        text_cases()
    if "--text-only" not in sys.argv:
        voice_cases()
