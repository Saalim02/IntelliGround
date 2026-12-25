"""Opt-in isolated negative controls and an English recovery using real generation and review."""

import asyncio
import json
import os
import uuid
import time
from copy import deepcopy
from types import SimpleNamespace
from langchain_core.messages import AIMessage
from run_stage5 import uid, fixture, upload, SessionLocal, emit, UploadFile, io, Headers
from run_stage3_blocker import events
from app.services import document_intelligence_service as panels
from app.services.llm.base import LLMProviderError
from app.services.llm.fallback import FallbackChatModel


async def main():
    data = fixture(120, "large")
    f = UploadFile(
        io.BytesIO(data),
        filename="report.pdf",
        headers=Headers({"content-type": "application/pdf"}),
    )
    with SessionLocal() as db:
        doc = await upload.upload_pdf(
            f, "eng", str(uuid.uuid4()), "", False, SimpleNamespace(id=uid), db
        )
        assert doc.status == "success"
    _, chunks = panels._load_evidence(uid)
    key = os.environ["OPENAI_API_KEY"]
    facts = []
    for page, title, quote in [
        (1, "Project start", "The project began on March 12."),
        (60, "Inspection findings", "The inspection found 17 defects."),
        (120, "Repair budget", "The final repair budget was 450 dollars."),
    ]:
        c = next(c for c in chunks if c["page_number"] == page)
        facts.append(
            dict(
                title=title,
                source_quote=quote,
                text=quote,
                evidence=[{"chunk_id": c["chunk_id"]}],
            )
        )

    def draft():
        return {"main_conclusions": deepcopy(facts), "unsupported_items": []}

    for issue in ("causation", "omission", "topic"):
        bad = draft()
        if issue == "causation":
            bad["main_conclusions"][2]["text"] = (
                "The 17 defects led to the final repair budget of 450 dollars."
            )
        if issue == "omission":
            bad["main_conclusions"].pop(1)
        assert panels._assemble_findings(bad, chunks)
        if issue == "topic":
            bad["topics"][1]["evidence"] = [
                {"chunk_id": facts[2]["evidence"][0]["chunk_id"]}
            ]
        try:
            panels.verify_panel(bad, chunks, "en", key)
            emit(control=issue, result="MISSED")
        except LLMProviderError as e:
            emit(control=issue, result=e.category)

    # Replay the earlier failure as the first candidate. Use only the configured
    # OpenAI fallback for the live retry to avoid another quota-bound Evon call.
    gateway = panels.get_llm(key)
    assert gateway.fallback_name == "openai"
    actual = gateway.fallback

    class Replay:
        calls = 0

        def invoke(self, messages, **options):
            self.calls += 1
            if self.calls == 1:
                wrong = draft()
                for item, text in zip(
                    wrong["main_conclusions"],
                    [
                        "El proyecto comenzó el 12 de marzo.",
                        "La inspección identificó 17 defectos.",
                        "El presupuesto final de reparaciones se estableció en 450 dólares.",
                    ],
                ):
                    item["text"] = text
                return AIMessage(content=json.dumps(wrong))
            assert self.calls == 2
            return actual.invoke(messages, **options)

    provider = Replay()
    panels.get_llm = lambda _: FallbackChatModel(
        primary=provider,
        primary_name="openai",
        primary_model=gateway.fallback_model,
        metadata_sink=gateway.metadata_sink,
    )
    t = time.monotonic()
    try:
        out = panels.generate_document_summary(uid, key, "en", "short")
        emit(
            result=out["status"],
            short=out["short_summary"],
            summary=out["detailed_summary"],
            topics=[
                [
                    x["title"],
                    x["explanation"],
                    x["canonical_question"],
                    x["supporting_pages"],
                    x["supporting_chunk_ids"],
                ]
                for x in out["topics"]
            ],
            pages=[r["page_number"] for r in out["evidence"]],
            calls=provider.calls,
            elapsed_ms=round((time.monotonic() - t) * 1000),
            recovery=events[-1]["language_recovery_ms"],
        )
    except Exception as e:
        emit(
            error=type(e).__name__,
            category=getattr(e, "category", None),
            calls=provider.calls,
        )


if __name__ == "__main__":
    asyncio.run(main())
