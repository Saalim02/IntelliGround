"""Stage 5 tests in the isolated conftest database and storage."""

import asyncio
import io
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import fitz
import pytest
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers
from langchain_core.embeddings import Embeddings

from app.api.routes import upload, page_images
from app.services import (
    panel_cache,
    vector_store_service as vs,
    upload_progress_service as jobs,
)
from app.services.document_intelligence_service import _representative_records
from app.services.document_registry_service import get_active_document
from app.services.evaluation import evaluation_service as evaluation
from app.services.summary_storage_service import load_summary_source
from app.services.user_storage_service import get_user_storage_dir
from app.services.pdf_service import check_page_size
from app.services.voice_dialogue import local_plan
from app.services.voice_intent_service import classify_intent


def pdf():
    with fitz.open() as doc:
        doc.new_page().insert_text(
            (40, 90),
            "The inspection began on Monday. Teams identified 17 defects and completed repairs.",
        )
        return doc.tobytes()


async def submit(uid, data, **kwargs):
    job = str(uuid.uuid4())
    file = UploadFile(
        io.BytesIO(data),
        filename="test.pdf",
        headers=Headers({"content-type": "application/pdf"}),
    )
    response = await upload.upload_pdf(
        file,
        "eng",
        job,
        "",
        False,
        SimpleNamespace(id=uid),
        None,
        deferred=True,
        **kwargs,
    )
    assert response.status_code == 202
    assert json.loads(response.body)["job_id"] == job
    return job


def drain():
    upload._workers.submit(lambda: None).result(timeout=15)


class Fake(Embeddings):
    calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, text):
        return [0.0] * 384


def test_async_ready_reuse_preview_and_isolation(monkeypatch):
    fake = Fake()
    monkeypatch.setattr(vs, "get_embedding_model", lambda: fake)
    uid = 800001
    data = pdf()
    job = asyncio.run(submit(uid, data))
    drain()
    out = jobs.get_job(uid, job)
    assert out["status"] == "completed"
    assert jobs.get_job(uid + 1, job) is None
    doc = out["document_id"]
    folder = get_user_storage_dir(uid) / "vectorstores" / doc
    assert vs.document_vectorstore_available(uid, doc)
    assert not list(folder.glob("*.png"))
    assert "17 defects" in load_summary_source(doc, uid)
    preview = page_images.get_page_image(doc, "page_1.png", SimpleNamespace(id=uid))
    assert preview.body.startswith(b"\x89PNG")
    assert (folder / "page_1.png").read_bytes() == preview.body
    for account, name in [(uid + 1, "page_1.png"), (uid, "page_2.png")]:
        with pytest.raises(HTTPException) as error:
            page_images.get_page_image(doc, name, SimpleNamespace(id=account))
        assert error.value.status_code == 404
    repeat = asyncio.run(submit(uid, data))
    drain()
    assert jobs.get_job(uid, repeat)["document_id"] == doc and fake.calls == 1
    (folder / "index.faiss").unlink()
    rebuild = asyncio.run(submit(uid, data))
    drain()
    assert jobs.get_job(uid, rebuild)["document_id"] != doc and fake.calls == 2


def test_cancel_before_install_and_no_simultaneous_owner(monkeypatch):
    uid = 800003
    started = threading.Event()
    finish = threading.Event()

    def slow(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        return {"pages": [], "total_pages": 1}

    monkeypatch.setattr(upload, "extract_text_from_pdf", slow)
    data = pdf()
    job = asyncio.run(submit(uid, data))
    try:
        assert started.wait(2)
        assert jobs.get_job(uid, job)["status"] == "processing"
        with pytest.raises(HTTPException) as error:
            asyncio.run(submit(uid, data))
        assert error.value.status_code == 409
        assert jobs.cancel_job(uid + 1, job) is None
        assert jobs.cancel_job(uid, job)["status"] == "cancelled"
    finally:
        finish.set()
        drain()
    assert jobs.get_job(uid, job)["status"] == "cancelled"
    assert not list((get_user_storage_dir(uid) / "uploads").glob("*.pdf"))
    assert not get_active_document(uid)


def test_install_is_point_of_no_return():
    job = str(uuid.uuid4())
    jobs.start_job(800007, job)
    jobs.update_job(800007, job, 65, "staged")
    assert jobs.cancel_job(800007, job)["status"] == "processing"
    assert jobs.complete_job(800007, job)["status"] == "completed"


def test_reject_oversize_render_and_preserve_page_order():
    with pytest.raises(ValueError):
        check_page_size(SimpleNamespace(rect=fitz.Rect(0, 0, 9000, 9000)), 2)
    fake = Fake()
    vectors = vs._BatchedEmbeddings(fake, batch_size=1).embed_documents(
        ["longer", "a", "longer"]
    )
    assert len(vectors) == 3 and fake.calls == 2


def test_rare_middle_and_off_grid_findings():
    records = [SimpleNamespace(text=f"Routine checklist page {i}") for i in range(120)]
    records[28].text = "Access denied after closing."
    records[77].text = "No additional fees are due."
    selected = _representative_records(records, 24)
    assert len(selected) == 24
    for i in (0, 28, 59, 77, 119):
        assert records[i] in selected


def test_authorized_panel_cache_concurrency_invalidation(monkeypatch):
    state = {"sha256": "v1", "active_doc_id": "fixture", "active_filename": "a.pdf"}
    monkeypatch.setattr(panel_cache, "get_active_document", lambda uid: state)
    for uid in (800004, 800005):
        folder = get_user_storage_dir(uid) / "vectorstores" / "fixture"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "sparse_index.json").write_text("[]")
    calls = []

    def fetch(uid=800004, language="en", kind="summary"):
        def generate():
            calls.append(uid)
            return dict(
                status="success",
                response_language=language,
                response_length="short",
                topics=[{"title": "Test"}],
                short_summary="Summary",
            )

        return panel_cache.validated_panel(
            uid, "fixture", language, "short", kind, generate
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(fetch, [800004] * 5))
    assert len(calls) == 1
    results[0]["topics"].clear()
    assert fetch(kind="topics")["topics"] and len(calls) == 1
    fetch(800005)
    fetch(language="hi")
    state["sha256"] = "v2"
    fetch()
    (folder / "sparse_index.json").write_text("[1]")
    fetch(800005)
    (folder / "sparse_index.json").write_text("[22]")
    fetch(800005)
    assert len(calls) == 6
    monkeypatch.setenv("OPENAI_MODEL", "changed")
    fetch()
    assert len(calls) == 7


def test_all_independent_judges_overlap_and_must_finish(monkeypatch):
    barrier = threading.Barrier(3)

    def review(**kwargs):
        barrier.wait(timeout=5)
        return SimpleNamespace(score=1.0)

    for name in ("source_relevance", "grounding", "answer_correctness"):
        monkeypatch.setattr(evaluation, f"evaluate_{name}_with_llm", review)
    result = evaluation.evaluate_rag_response(
        question="When?",
        answer="Monday.",
        retrieved_chunks=[
            dict(
                chunk_id=1, page_number=1, text="Monday.", file_name="a.pdf", score=0.2
            )
        ],
        evidence=[dict(page_number=1, snippet="Monday.")],
        api_key="test",
    )
    assert result.grounding == result.answer_correctness == 1.0


@pytest.mark.parametrize(
    "greeting", ["आप कैसे हैं", "ನೀವು ಹೇಗಿದ್ದೀರಿ", "நீங்கள் எப்படி இருக்கிறீர்கள்", "আপনি কেমন আছেন"]
)
def test_local_voice_plan_only_for_standalone_social_turn(greeting):
    assert local_plan(greeting, classify_intent(greeting)).act == "wellbeing"
    mixed = greeting + " Explain section 3"
    assert local_plan(mixed, classify_intent(mixed)) is None


def test_sampled_summary_composes_only_source_bound_findings():
    from app.services.document_intelligence_service import _assemble_findings

    chunks = [
        dict(chunk_id=i, page_number=i, text=t)
        for i, t in [
            (1, "Started in March."),
            (60, "17 defects."),
            (120, "Budget 450."),
        ]
    ]
    candidate = {
        "main_conclusions": [
            dict(
                text=c["text"],
                title="Finding",
                canonical_topic="Finding",
                source_quote=c["text"],
                evidence=[{"chunk_id": c["chunk_id"]}],
            )
            for c in chunks
        ],
        "detailed_summary": "Unsupported bridge.",
    }
    assert _assemble_findings(candidate, chunks)
    assert (
        candidate["detailed_summary"] == "Started in March.\n17 defects.\nBudget 450."
    )
    assert [e["chunk_id"] for e in candidate["evidence"]] == [1, 60, 120]
    candidate["main_conclusions"][1]["source_quote"] = "Budget 450."
    assert not _assemble_findings(candidate, chunks)


def test_orphaned_job_fails_after_worker_lease_released():
    job_id = str(uuid.uuid4())
    jobs.start_job(800009, job_id)
    assert (
        upload.upload_progress(job_id, SimpleNamespace(id=800009))["status"] == "failed"
    )


@pytest.mark.parametrize(
    "field,expected",
    [
        ("unsupported_links", "invalid_grounding"),
        ("missing_key_findings", "invalid_grounding"),
        ("mismatched_topics", "invalid_grounding"),
        ("detected_prose_language", "wrong_language"),
    ],
)
def test_specific_finding_errors_override_positive_verdict(
    monkeypatch, field, expected
):
    from app.services.evaluation import document_panel_judge as judge
    from app.services.llm.base import LLMProviderError

    verdict = dict(
        grounded=True,
        answerable=True,
        language_correct=True,
        semantic_identity_preserved=True,
        reason="Accepted",
        detected_prose_language="en",
        unsupported_links=[],
        missing_key_findings=[],
        mismatched_topics=[],
    )
    verdict[field] = "es" if field == "detected_prose_language" else ["unsupported"]
    monkeypatch.setattr(
        judge,
        "get_judge_llm",
        lambda _: SimpleNamespace(
            with_structured_output=lambda schema: SimpleNamespace(
                invoke=lambda msgs: verdict
            )
        ),
    )
    with pytest.raises(LLMProviderError) as error:
        judge.verify_panel({"sampled_findings": True}, [], "en", "fake")
    assert error.value.category == expected


def test_english_recovery_rebuilds_once_without_another_translation(monkeypatch):
    from langchain_core.messages import AIMessage
    from app.services import document_intelligence_service as service
    from app.services.llm.base import LLMProviderError
    from test_llm_providers import gateway_for

    source = "Repairs are mandatory only after a failed inspection."
    chunk = dict(
        chunk_id=79, page_number=5, text=source, doc_id="id", file_name="report.pdf"
    )
    active = dict(active_doc_id="id", active_filename="report.pdf", indexed_chunks=32)
    monkeypatch.setattr(service, "_base", lambda *a: (active, [chunk], "en"))
    drafts = iter(["Las reparaciones son obligatorias.", source])
    calls = []

    def invoke(messages, **kwargs):
        calls.append(messages)
        return AIMessage(
            content=json.dumps(
                dict(
                    main_conclusions=[
                        dict(
                            title="Repair conditions",
                            text=next(drafts),
                            source_quote=source,
                            evidence=[{"chunk_id": 79}],
                        )
                    ]
                )
            )
        )

    monkeypatch.setattr(
        service, "get_llm", lambda _: gateway_for(SimpleNamespace(invoke=invoke), None)
    )
    reviewed = []

    def review(candidate, evidence, language, key):
        reviewed.append(candidate)
        if candidate["short_summary"] != source:
            raise LLMProviderError("Rejected", category="wrong_language")

    monkeypatch.setattr(service, "verify_panel", review)
    out = service.generate_document_summary(3, "fake", "en", "short")
    assert len(calls) == len(reviewed) == 2
    assert out["short_summary"] == out["detailed_summary"] == source
    assert out["topics"][0]["canonical_question"] == source
    assert out["topics"][0]["supporting_chunk_ids"] == [79]


def test_parallel_owners_and_same_data_never_share_index(monkeypatch):
    monkeypatch.setattr(vs, "get_embedding_model", lambda: Fake())
    data = pdf()

    async def both():
        return await asyncio.gather(submit(800011, data), submit(800012, data))

    first, second = asyncio.run(both())
    drain()
    a, b = jobs.get_job(800011, first), jobs.get_job(800012, second)
    assert a["status"] == b["status"] == "completed"
    assert a["document_id"] != b["document_id"]
    assert not vs.document_vectorstore_available(800011, b["document_id"])
    assert jobs.get_job(800012, first) is None


def test_coverage_gate_rejects_lost_finding_even_if_reviewer_would_approve():
    from app.services.evaluation.document_panel_judge import (
        verify_panel,
        check_finding_coverage,
    )
    from app.services.llm.base import LLMProviderError

    evidence = [
        {"chunk_id": i, "text": f"Routine checklist section {i}"} for i in range(24)
    ]
    for i, text in [
        (0, "Project began in March."),
        (11, "Inspection found 17 defects."),
        (23, "Repair budget is 450."),
    ]:
        evidence[i]["text"] = text
    draft = {
        "sampled_findings": True,
        "main_conclusions": [{"evidence": [{"chunk_id": i}]} for i in (0, 23)],
    }
    with pytest.raises(LLMProviderError) as error:
        verify_panel(draft, evidence, "en", "fake")
    assert error.value.category == "invalid_grounding"
    draft["main_conclusions"].append({"evidence": [{"chunk_id": 11}]})
    check_finding_coverage(draft, evidence)


def test_failed_sparse_write_never_publishes_or_leaves_staging(monkeypatch):
    uid = 800014
    monkeypatch.setattr(vs, "get_embedding_model", lambda: Fake())
    monkeypatch.setattr(vs, "save_sparse_index", lambda *args: None)
    job = asyncio.run(submit(uid, pdf()))
    drain()
    assert jobs.get_job(uid, job)["status"] == "failed"
    assert not get_active_document(uid)
    root = get_user_storage_dir(uid)
    assert not list((root / "uploads").glob("*.pdf"))
    assert not list((root / "vectorstores").glob(".vectorstore_tmp_*"))


def test_sync_upload_remains_compatible(monkeypatch):
    monkeypatch.setattr(vs, "get_embedding_model", lambda: Fake())
    uid = 800015
    job = str(uuid.uuid4())
    file = UploadFile(
        io.BytesIO(pdf()),
        filename="test.pdf",
        headers=Headers({"content-type": "application/pdf"}),
    )
    result = asyncio.run(
        upload.upload_pdf(file, "eng", job, "", False, SimpleNamespace(id=uid), None)
    )
    assert result.status == "success" and result.preview_chunk
    assert jobs.get_job(uid, job)["status"] == "completed"
    assert vs.document_vectorstore_available(uid, result.active_doc_id)


def test_panel_limits_use_authenticated_owner_and_endpoint():
    from app.api.routes.document_intelligence import _limit_panel
    for _ in range(20):
        _limit_panel(800017,"summary")
    with pytest.raises(HTTPException) as error:
        _limit_panel(800017,"summary")
    assert error.value.status_code==429 and int(error.value.headers["Retry-After"])>0
    _limit_panel(800018,"summary")
    _limit_panel(800017,"questions")
