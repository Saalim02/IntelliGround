"""Opt-in paid comparison on synthetic PDFs. Supply --voice PATH for a public sample."""

import asyncio, sys, subprocess, time, uuid
from run_stage5 import (
    runtime,
    fixture,
    upload,
    SessionLocal,
    perf,
    emit,
    UploadFile,
    Headers,
    io,
)
from run_stage3_blocker import (
    User,
    panels,
    query,
    QueryRequest,
    QueryResponse,
    DocumentLanguageRequest,
    events,
)
from app.services.llm.fallback import generation_is_current, FallbackChatModel
from app.api.routes import voice
from app.services.conversation_service import create_conversation

original = FallbackChatModel._collect_stream


def trace(self, *a, **kw):
    result = original(self, *a, **kw)
    emit(first_token=result.response_metadata.get("first_token_ms"))
    return result


FallbackChatModel._collect_stream = trace


def report(case, t, **values):
    emit(
        case=case,
        total=round(1000 * (time.perf_counter() - t), 2),
        timings={
            k: round(sum(v), 2) for k, v in perf._samples.items() if k.startswith("qa.")
        },
        providers=[
            [
                e[k]
                for k in (
                    "provider",
                    "fallback_triggered",
                    "fallback_reason",
                    "duration_ms",
                    "language_recovery_ms",
                )
            ]
            for e in events
        ],
        **values,
    )


async def speech(db, u, path):
    cid = create_conversation(
        db,
        u,
        document={
            "active_doc_id": voice.NO_DOCUMENT_ID,
            "active_filename": voice.NO_DOCUMENT_NAME,
        },
        mode="voice",
        response_language="en",
        speech_input_language="auto",
        speech_output_language="auto",
    ).id
    db.refresh(u)
    db.expunge(u)
    voice._websocket_user = lambda _: u
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "quiet",
            "-i",
            path,
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ]
    )

    class Client:
        i = 0
        end = False
        timings = {}

        async def accept(self):
            pass

        async def close(self, **kw):
            pass

        async def receive_json(self):
            return {"type": "auth", "welcome": False}

        async def receive(self):
            if self.end:
                return {"type": "websocket.disconnect"}
            await asyncio.sleep(0.032)
            i = self.i
            self.i += 1024
            if i < len(data):
                self.start = time.perf_counter()
            return {"bytes": data[i : i + 1024].ljust(1024, b"\0")}

        async def send_json(self, msg):
            k = msg["type"]
            if k == "speaking":
                emit(
                    language=msg.get("voice_response_language"),
                    has_evidence=bool(msg.get("evidence")),
                )
            if k not in self.timings and hasattr(self, "start"):
                self.timings[k] = round(1000 * (time.perf_counter() - self.start))
            if k in ("error", "audio_complete", "speech_unavailable"):
                self.end = True

    client = Client()
    await asyncio.wait_for(voice.voice_stream(client, cid), 30)
    emit(
        voice=client.timings,
        providers=[[e["provider"],e["fallback_triggered"]] for e in events],
        plan=perf._samples.get("qa.voice_plan", [None])[-1],
        tts=perf._samples.get("voice.first_audio", [None])[-1],
    )


async def main():
    with SessionLocal() as db:
        user = User(email=f"{uuid.uuid4()}@example.org", is_active=True)
        db.add(user)
        db.commit()
        if "--voice" in sys.argv:
            await speech(db, user, sys.argv[-1])
            return
        for kind in ("summary", "topics", "questions", "direct", "recovery"):
            if "--summary-only" in sys.argv and kind not in ("summary", "topics"):
                continue
            if kind in ("summary", "direct"):
                data = fixture(120 if kind == "summary" else 2, kind)
                if kind == "direct":
                    import fitz

                    with fitz.open() as pdf:
                        pdf.new_page().insert_text(
                            (40, 90),
                            "The training workshop starts at 09:17 in Room Two.\nAttendees must bring photo identification.",
                        )
                        data = pdf.tobytes()
                f = UploadFile(
                    io.BytesIO(data),
                    filename="site.pdf",
                    headers=Headers({"content-type": "application/pdf"}),
                )
                doc = (
                    await upload.upload_pdf(
                        f, "eng", str(uuid.uuid4()), "", False, user, db
                    )
                ).active_doc_id
            perf._samples.clear()
            events.clear()
            t = time.perf_counter()
            try:
                if kind in ("direct", "recovery"):
                    direct = kind == "direct"
                    token = generation_is_current.set(lambda: True) if direct else None
                    try:
                        out = QueryResponse.model_validate(
                            query.ask_question(
                                QueryRequest(
                                    document_id=doc,
                                    response_length="short",
                                    question="When does the workshop start?"
                                    if direct
                                    else "कार्यशाळा कुठे होणार आहे?",
                                    response_language="en" if direct else "hi",
                                ),
                                user,
                                db,
                            )
                        )
                    finally:
                        if token:
                            generation_is_current.reset(token)
                    report(
                        kind,
                        t,
                        status=out.status,
                        answer=out.answer,
                        scores=[
                            out.evaluation.grounding,
                            out.evaluation.citation_quality,
                        ]
                        if out.evaluation
                        else [],
                    )
                else:
                    out = getattr(panels, "document_" + kind)(
                        DocumentLanguageRequest(
                            document_id=doc,
                            response_language="en",
                            response_length="short",
                        ),
                        user,
                        db,
                    )
                    report(
                        kind,
                        t,
                        coverage=out.get("coverage"),
                        status=out["status"],
                        summary=out.get("detailed_summary"),
                        short=out.get("short_summary"),
                        pages=[e["page_number"] for e in out.get("evidence", [])],
                        count=len(out.get(kind, [])),
                    )
            except Exception as exc:
                report(
                    kind,
                    t,
                    error=type(exc).__name__,
                    category=exc.detail.get("failure_category") if isinstance(getattr(exc,"detail",None),dict) else None,
                    status=getattr(exc, "status_code", None),
                )
                if "--summary-only" in sys.argv: break


if __name__ == "__main__":
    if "--trace" in sys.argv:
        from run_stage3_blocker import trace_synthetic_provider_calls
        trace_synthetic_provider_calls()
    asyncio.run(main())
