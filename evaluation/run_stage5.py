"""Isolated CPU ingestion and retrieval benchmark. No provider requests."""

import sys
import asyncio, io, json, resource, time, uuid, statistics
from types import SimpleNamespace
from run_stage3_blocker import runtime, fitz, init_db, SessionLocal, engine, STORAGE_DIR
from fastapi import UploadFile
from starlette.datastructures import Headers
from app.api.routes import upload
from app.services import (
    pdf_service,
    performance_service as perf,
    vector_store_service as vs,
    retrieval_service as search,
)
from app.services.document_intelligence_service import _load_evidence
from pathlib import Path

assert (
    Path(STORAGE_DIR).resolve().parent
    == runtime
    == Path(engine.url.database).resolve().parent
)
init_db()
uid = 721
now = time.perf_counter


def timed(obj, name, label):
    original = getattr(obj, name)

    def wrapped(*args, **kw):
        with perf.measure(label):
            return original(*args, **kw)

    setattr(obj, name, wrapped)


timed(pdf_service, "_perform_ocr", "ocr")
timed(vs._BatchedEmbeddings, "embed_documents", "encode")
timed(vs, "get_embedding_model", "init")
timed(vs.FAISS, "from_documents", "dense_total")
timed(vs.BM25Index, "from_documents", "sparse_build")
timed(vs, "save_sparse_index", "sparse_save")


def fixture(n, kind):
    with fitz.open() as doc:
        for i in range(1, n + 1):
            p = doc.new_page()
            fact = {
                1: "The project began on March 12.",
                n // 2: "The inspection found 17 defects.",
                n: "The final repair budget was 450 dollars.",
            }.get(i, "Routine inspection found no additional changes.")
            p.insert_text(
                (40, 65),
                f"Site report section {i}\n{fact}\nInspection teams checked the inventory and verified the equipment logs.",
            )
            if (
                kind == "scan"
                or (kind == "mixed" and i == 2)
                or (kind == "long-mixed" and i in (1, n // 2, n))
            ):
                png = p.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes()
                doc.delete_page(i - 1)
                p = doc.new_page()
                p.insert_image(p.rect, stream=png)
        return doc.tobytes(garbage=4, deflate=True)


def emit(**row):
    print(json.dumps(row), flush=True)


async def run():
    cases = [
        (2, "cold"),
        (2, "warm"),
        (24, "medium"),
        (120, "large"),
        (2, "scan"),
        (6, "mixed"),
        (6, "duplicate"),
    ]
    if "--deferred" in sys.argv:
        cases.append((120, "long-mixed"))
    for n, kind in cases:
        if kind != "duplicate":
            data = fixture(n, kind)
        f = UploadFile(
            io.BytesIO(data),
            filename="site.pdf",
            headers=Headers({"content-type": "application/pdf"}),
        )
        perf._samples.clear()
        start = now()
        cpu = time.process_time()
        with SessionLocal() as db:
            job_id = str(uuid.uuid4())
            args = (f, "eng", job_id, "", False, SimpleNamespace(id=uid), db)
            if "--deferred" in sys.argv:
                result = await upload.upload_pdf(*args, deferred=True)
                assert result.status_code == 202
                ack = (now() - start) * 1000
                # Barrier behind this one job. Exclude UI polling interval.
                await asyncio.wrap_future(upload._workers.submit(lambda: None))
                job = upload.get_job(uid, job_id)
                assert job["status"] == "completed", job["status"]
                doc_id = job["document_id"]
            else:
                result = await upload.upload_pdf(*args)
                assert result.status == "success"
                ack = (now() - start) * 1000
                doc_id = result.active_doc_id
        ms = (now() - start) * 1000
        stages = {k: round(sum(v), 2) for k, v in perf._samples.items()}
        emit(
            kind=kind,
            ack=round(ack, 2),
            pages=n,
            bytes=len(data),
            ready=round(ms, 2),
            cpu_percent=round((time.process_time() - cpu) * 100000 / ms),
            peak_mib=resource.getrusage(0).ru_maxrss // 1024,
            stages=stages,
        )
        if "--deferred" in sys.argv:
            from app.services.pdf_image_service import indexed_preview

            for mode in ("first", "repeat"):
                t = now()
                assert indexed_preview(uid, doc_id, 1).startswith(b"\x89PNG")
                emit(preview=kind, mode=mode, ms=round((now() - t) * 1000, 2))
            if n == 120:
                chunks = _load_evidence(uid)[1]
                for page, token in [
                    (1, "March 12"),
                    (60, "17 defects"),
                    (120, "450 dollars"),
                ]:
                    assert any(
                        c["page_number"] == page and token in c["text"] for c in chunks
                    ), page
                emit(coverage=kind, pages=[x["page_number"] for x in chunks])
        if kind == "large":
            for mode in ("unique", "cached", "evidence"):
                times = []
                for i in range(30):
                    t = now()
                    if mode == "evidence":
                        chunks = _load_evidence(uid)[1]
                        assert chunks
                    else:
                        assert search.retrieve_relevant_chunks(
                            f"What did section {i + 1} report?", uid
                        )["retrieved_chunks"]
                    times.append((now() - t) * 1000)
                emit(
                    mode=mode,
                    n=len(times),
                    first=round(times[0], 2),
                    p50=round(statistics.median(times), 2),
                    p95=round(
                        statistics.quantiles(times, n=20, method="inclusive")[18], 2
                    ),
                )


if __name__ == "__main__":
    asyncio.run(run())
