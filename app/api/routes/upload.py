import asyncio
import hashlib
import json
import fcntl
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from fastapi.responses import JSONResponse
from app.services.performance_service import performance_context
from app.services.user_storage_service import get_user_storage_dir
from app.services.vector_store_service import (
    document_vectorstore_matches_identity,
    vectorstore_read_lock,
    load_vectorstore,
)
from app.services.pdf_service import pdf_lock
from app.services.upload_progress_service import cancel_job
import logging
import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException,
    Depends,
)
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.services.validation_service import validate_pdf_file

from app.models.auth_models import User
from app.core.database import get_db, SessionLocal
from app.services.conversation_service import (
    get_owned_conversation,
    validate_document_reupload,
)
from app.services.security.auth_dependencies import get_current_user

from app.services.document_cleanup_service import (
    cleanup_failed_upload,
)

from app.utils.file_handler import save_uploaded_file

from app.services.pdf_service import (
    extract_text_from_pdf,
    SUPPORTED_OCR_LANGUAGES,
)
from app.services.language_detection_service import detect_text_language

from app.models.response_models import UploadPDFResponse

from app.utils.metadata_builder import build_chunk_metadata

from app.utils.debug_exporter import export_debug_files

from app.services.document_registry_service import (
    save_active_document,
    get_active_document,
    clear_active_document,
)

from app.services.vector_store_service import (
    convert_chunks_to_documents,
    begin_vectorstore_transaction,
    validate_staged_indexes,
)
from app.services.upload_progress_service import (
    complete_job,
    fail_job,
    get_job,
    normalize_job_id,
    start_job,
    update_job,
)
from app.services.performance_service import measure

logger = logging.getLogger(__name__)

router = APIRouter()


# A single ingestion worker keeps PyMuPDF and E5 memory predictable.
# At most two additional validated files can wait in this process.
_workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-ingestion")
_capacity = threading.BoundedSemaphore(3)


def _file_hash(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _reuse(uid, job_id, filename, digest, language):
    active = get_active_document(uid) or {}
    if (
        active.get("sha256"),
        active.get("active_filename"),
        active.get("input_language"),
    ) != (digest, filename, language):
        return None
    doc = active["active_doc_id"]
    directory = get_user_storage_dir(uid) / "vectorstores" / doc
    with vectorstore_read_lock(uid, doc):
        try:
            info = json.loads((directory / "source.json").read_text())
            path = get_user_storage_dir(uid) / "uploads" / info["file"]
            if (
                info["version"] != 1
                or info["sha256"] != digest
                or path.resolve().parent
                != (get_user_storage_dir(uid) / "uploads").resolve()
                or info["result"].get("active_doc_id") != doc
                or str(path) != active.get("source_path")
                or _file_hash(path) != digest
                or not (directory / "summary.txt").is_file()
                or not document_vectorstore_matches_identity(uid, doc, filename)
                or load_vectorstore(uid, doc) is None
            ):
                return None
            return UploadPDFResponse(
                **{
                    **info["result"],
                    "job_id": job_id,
                    "response_language": active.get("response_language", "en"),
                }
            )
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            return None


def _progress(uid, job_id, *args, **kwargs):
    if update_job(uid, job_id, *args, **kwargs)["status"] == "cancelled":
        raise HTTPException(409, "Upload cancelled.")


def _worker(
    lease,
    uid,
    job_id,
    path,
    filename,
    size,
    digest,
    language,
    conversation_id,
    confirmed,
):
    try:
        with (
            performance_context(user_id=uid, job_id=job_id),
            measure("ingestion.worker"),
        ):
            with SessionLocal() as db:
                restore = None
                if conversation_id:
                    try:
                        owner = db.get(User, uid)
                        if not owner or not owner.is_active:
                            raise HTTPException(403, "Upload session unavailable.")
                        restore = get_owned_conversation(db, owner, conversation_id)
                        verified, _ = validate_document_reupload(
                            restore,
                            filename=filename,
                            sha256=digest,
                            confirmed_replacement=confirmed,
                        )
                        if not verified:
                            raise HTTPException(
                                409, "Document changed. Reopen its conversation."
                            )
                    except Exception:
                        Path(path).unlink(missing_ok=True)
                        raise
                result = _process(
                    uid, job_id, path, filename, size, digest, language, restore, db
                )
            if result.status == "success":
                complete_job(
                    uid,
                    job_id,
                    document_id=result.active_doc_id,
                    result=result.model_dump(exclude={"preview_chunk"}),
                )
            return result
    except Exception as exc:
        detail = "PDF processing could not be completed."
        if (
            isinstance(exc, HTTPException)
            and exc.status_code == 400
            and isinstance(exc.detail, str)
        ):
            detail = exc.detail
        fail_job(uid, job_id, detail)
        raise
    finally:
        lease.close()
        _capacity.release()


@router.post(
    "/upload-pdf",
    response_model=UploadPDFResponse,
)
async def upload_pdf(
    file: UploadFile = File(...),
    language: str = Form(default="auto"),
    job_id: str = Form(default=""),
    conversation_id: str = Form(default=""),
    confirm_replacement: bool = Form(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    deferred: bool = Form(False),
):
    uid = current_user.id
    try:
        job_id = normalize_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    lease = (get_user_storage_dir(uid) / ".ingestion.lock").open("a+")
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lease.close()
        raise HTTPException(409, "An upload is already processing for this account.")
    if not _capacity.acquire(blocking=False):
        lease.close()
        raise HTTPException(
            503,
            "PDF processing is busy. Please retry shortly.",
            headers={"Retry-After": "3"},
        )
    saved_path = None
    started = False
    restore_conversation = None
    try:
        if get_job(uid, job_id) is not None:
            raise HTTPException(status_code=409, detail="Upload job already exists.")
        start_job(uid, job_id, file.filename)
        started = True
        # -----------------------------------
        # VALIDATE OCR LANGUAGE
        # -----------------------------------
        if language not in SUPPORTED_OCR_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported OCR language: {language}. "
                    f"Supported languages: "
                    f"{', '.join(SUPPORTED_OCR_LANGUAGES.keys())}"
                ),
            )

        if conversation_id:
            restore_conversation = get_owned_conversation(
                db, current_user, conversation_id
            )

        # -----------------------------------
        # VALIDATE PDF
        # -----------------------------------
        with measure("ingestion.validation", job_id=job_id, user_id=uid):
            await validate_pdf_file(file)
        update_job(uid, job_id, 10, "PDF received and validated")

        # -----------------------------------
        # SAVE PDF
        # -----------------------------------
        with measure("ingestion.upload_save", job_id=job_id, user_id=uid):
            (
                original_filename,
                saved_path,
                file_size_mb,
            ) = await save_uploaded_file(file, user_id=uid)
        document_sha256 = await run_in_threadpool(_file_hash, saved_path)
        if restore_conversation:
            verified, reason = validate_document_reupload(
                restore_conversation,
                filename=original_filename,
                sha256=document_sha256,
                confirmed_replacement=confirm_replacement,
            )
            if not verified:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "DOCUMENT_IDENTITY_UNVERIFIED",
                        "message": reason,
                        "requires_confirmation": True,
                    },
                )

        _progress(uid, job_id, 10, "Queued for extraction")
        future = _workers.submit(
            copy_context().run,
            _worker,
            lease,
            uid,
            job_id,
            saved_path,
            original_filename,
            file_size_mb,
            document_sha256,
            language,
            conversation_id,
            confirm_replacement,
        )
    except BaseException:
        lease.close()
        _capacity.release()
        if saved_path:
            Path(saved_path).unlink(missing_ok=True)
        if started:
            fail_job(uid, job_id, "PDF upload failed.")
        raise
    if deferred is True:
        return JSONResponse({"status": "processing", "job_id": job_id}, status_code=202)
    return await asyncio.shield(asyncio.wrap_future(future))


def _process(
    uid,
    job_id,
    saved_path,
    original_filename,
    file_size_mb,
    document_sha256,
    language,
    restore_conversation,
    db,
):
    doc_id = vectorstore_transaction = debug_transaction = previous_registry = None
    registry_saved = False
    try:
        _progress(uid, job_id, 10, "Extracting PDF")
        if not restore_conversation:
            reused = _reuse(uid, job_id, original_filename, document_sha256, language)
            if reused:
                _progress(
                    uid,
                    job_id,
                    80,
                    "Verified existing indexes",
                    document_id=reused.active_doc_id,
                )
                Path(saved_path).unlink()
                return reused
        # -----------------------------------
        # EXTRACT PDF TEXT
        # -----------------------------------
        try:
            with measure(
                "ingestion.extraction", job_id=job_id, document_id=doc_id, user_id=uid
            ):

                def extraction_progress(completed, total):
                    if completed == total or completed % max(1, total // 50) == 0:
                        _progress(
                            uid,
                            job_id,
                            10 + round(10 * completed / max(total, 1)),
                            f"Extracting PDF pages ({completed}/{total})",
                        )

                def ocr_progress(page, total):
                    _progress(uid, job_id, 10, f"OCR processing (page {page}/{total})")

                with pdf_lock:
                    try:
                        pdf_data = extract_text_from_pdf(
                            saved_path,
                            language_hint=language,
                            progress_callback=extraction_progress,
                            ocr_callback=ocr_progress,
                        )
                    except TypeError as exc:
                        if "unexpected keyword argument" not in str(exc):
                            raise
                        pdf_data = extract_text_from_pdf(
                            saved_path, language_hint=language
                        )

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unreadable PDF. Check file, page size and OCR language.",
            ) from exc

        pages_data = pdf_data["pages"]
        total_pages = pdf_data["total_pages"]
        _progress(uid, job_id, 20, "Text extraction completed")

        extracted_text = "\n".join(page["text"] for page in pages_data)
        with measure(
            "ingestion.language_detection",
            job_id=job_id,
            document_id=doc_id,
            user_id=uid,
        ):
            detected_evidence_language = detect_text_language(extracted_text)[
                "language"
            ]
        _progress(uid, job_id, 30, "Document language detected")
        if detected_evidence_language == "und":
            detected_evidence_language = {
                "hin": "hi",
                "kan": "kn",
                "tam": "ta",
                "tel": "te",
                "mal": "ml",
                "mar": "mr",
                "guj": "gu",
                "ben": "bn",
                "pan": "pa",
                "urd": "ur",
                "eng": "en",
                "auto": "en",
            }.get(language, "en")

        # -----------------------------------
        # LOW TEXT / EXTRACTION QUALITY CHECK
        # -----------------------------------
        if not extracted_text.strip() or len(extracted_text.strip()) < 50:
            cleanup_failed_upload(
                user_id=uid,
                saved_path=saved_path,
                filename=None,
            )

            saved_path = None
            fail_job(
                uid, job_id, "Insufficient readable text was extracted from the PDF."
            )

            return UploadPDFResponse(
                status="error",
                filename=original_filename,
                saved_filename="",
                file_size_mb=file_size_mb,
                total_pages=total_pages,
                extracted_characters=len(extracted_text),
                num_chunks=0,
                selected_chunk_size=0,
                selected_chunk_overlap=0,
                preview_chunk=None,
                message=(
                    "Insufficient readable text was extracted "
                    "from this PDF, even after the selected "
                    "extraction/OCR process. Try selecting the "
                    "correct document language or uploading "
                    "a clearer PDF."
                ),
                job_id=job_id,
            )

        # -----------------------------------
        # DOCUMENT ID
        # -----------------------------------
        doc_id = (
            restore_conversation.document_id
            if restore_conversation
            else str(uuid.uuid4())
        )
        _progress(uid, job_id, 30, "PDF text ready", document_id=doc_id)

        # -----------------------------------
        # BUILD CHUNK METADATA
        # -----------------------------------
        with measure(
            "ingestion.chunking_metadata",
            job_id=job_id,
            document_id=doc_id,
            user_id=uid,
        ):
            metadata, chunk_configs = build_chunk_metadata(
                pages_data,
                original_filename,
                doc_id,
            )
        _progress(uid, job_id, 50, "Chunks created", document_id=doc_id)

        # -----------------------------------
        # CONVERT TO LANGCHAIN DOCUMENTS
        # -----------------------------------
        documents = convert_chunks_to_documents(
            metadata,
            original_filename,
        )
        _progress(uid, job_id, 55, "Indexing PDF", document_id=doc_id)

        if not documents:
            raise HTTPException(
                status_code=400,
                detail=("No usable text chunks could be created from this PDF."),
            )

        # -----------------------------------
        # CREATE AND SAVE VECTOR STORE
        # -----------------------------------
        previous_registry = get_active_document(uid)
        # The detected PDF language is source metadata, not the response
        # preference. Preserve the existing selector choice across uploads.
        selected_response_language = (
            previous_registry.get("response_language")
            if previous_registry and previous_registry.get("response_language")
            else "en"
        )
        with measure(
            "ingestion.embedding_and_index_build",
            job_id=job_id,
            document_id=doc_id,
            user_id=uid,
        ):
            vectorstore_transaction = begin_vectorstore_transaction(
                documents,
                user_id=uid,
                document_id=doc_id,
                progress_callback=lambda completed, total: _progress(
                    uid,
                    job_id,
                    55 + round(10 * completed / max(total, 1)),
                    f"Indexing · embedding chunks ({completed}/{total})",
                    document_id=doc_id,
                ),
            )
        # -----------------------------------
        # DYNAMIC CHUNK STATISTICS
        # -----------------------------------
        avg_chunk_size = (
            sum(config["chunk_size"] for config in chunk_configs) // len(chunk_configs)
            if chunk_configs
            else 0
        )

        avg_chunk_overlap = (
            sum(config["chunk_overlap"] for config in chunk_configs)
            // len(chunk_configs)
            if chunk_configs
            else 0
        )

        # -----------------------------------
        # SUCCESS RESPONSE
        # -----------------------------------
        result = UploadPDFResponse(
            status="success",
            active_doc_id=doc_id,
            filename=original_filename,
            saved_filename=saved_path.replace(
                "\\",
                "/",
            ).split("/")[-1],
            file_size_mb=file_size_mb,
            total_pages=total_pages,
            extracted_characters=len(extracted_text),
            num_chunks=len(metadata),
            selected_chunk_size=avg_chunk_size,
            selected_chunk_overlap=avg_chunk_overlap,
            preview_chunk=(metadata[0]["text"] if metadata else None),
            input_language=language,
            evidence_language=detected_evidence_language,
            response_language=selected_response_language,
            message=(
                "PDF uploaded, extracted, chunked, "
                "embedded, and stored successfully. "
                "Page previews are available on demand."
            ),
            job_id=job_id,
        )

        validate_staged_indexes(vectorstore_transaction, len(documents))
        staged = vectorstore_transaction.staged_dir
        (staged / "summary.txt").write_text(extracted_text, encoding="utf-8")
        (staged / "source.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "file": Path(saved_path).name,
                    "sha256": document_sha256,
                    "result": result.model_dump(exclude={"preview_chunk"}),
                }
            ),
            encoding="utf-8",
        )
        _progress(uid, job_id, 65, "Embeddings and indexes staged", document_id=doc_id)
        vectorstore_transaction.__enter__()
        vectorstore_transaction.install()
        _progress(
            uid, job_id, 80, "Dense and BM25 indexes installed", document_id=doc_id
        )

        # -----------------------------------
        # EXPORT DEBUG FILES
        # -----------------------------------
        with measure(
            "ingestion.debug_metadata_export",
            job_id=job_id,
            document_id=doc_id,
            user_id=uid,
        ):
            debug_transaction = export_debug_files(
                original_filename,
                pages_data,
                metadata,
                user_id=uid,
                document_id=doc_id,
                commit=False,
            )

        # Install both filesystem replacements before changing the registry.
        # Their backups remain available until every state change succeeds.
        debug_transaction.install()
        _progress(
            uid,
            job_id,
            90,
            "Indexes validated and metadata persisted",
            document_id=doc_id,
        )

        # -----------------------------------
        # ACTIVE DOCUMENT REGISTRY
        # -----------------------------------
        save_active_document(
            doc_id,
            original_filename,
            user_id=uid,
            input_language=language,
            evidence_language=detected_evidence_language,
            response_language=selected_response_language,
            total_pages=total_pages,
            source_path=saved_path,
            sha256=document_sha256,
        )
        registry_saved = True
        if restore_conversation:
            restore_conversation.document_path = saved_path
            restore_conversation.document_sha256 = document_sha256
            # Explicit replacement is allowed to change the historical
            # document identity only after the user confirms it. Keep the
            # conversation name aligned with the rebuilt index metadata.
            restore_conversation.document_name = original_filename
            restore_conversation.document_input_language = language
            restore_conversation.document_evidence_language = detected_evidence_language
            restore_conversation.document_total_pages = total_pages
            db.add(restore_conversation)
            db.commit()
        # Installation is reversible.  Keep both backups until the registry
        # and both filesystem replacements have been marked committed.
        vectorstore_transaction.mark_committed()
        debug_transaction.mark_committed()
        vectorstore_transaction.cleanup_backup()
        debug_transaction.cleanup_backup()
        vectorstore_transaction.__exit__(None, None, None)
        vectorstore_transaction = None
        debug_transaction = None

        return result
    except Exception as exc:
        if debug_transaction:
            debug_transaction.rollback(force=True)
        if vectorstore_transaction:
            vectorstore_transaction.__exit__(type(exc), exc, None)
        if registry_saved:
            if previous_registry:
                save_active_document(
                    previous_registry["active_doc_id"],
                    previous_registry["active_filename"],
                    uid,
                    **{
                        key: previous_registry.get(key)
                        for key in (
                            "input_language",
                            "evidence_language",
                            "response_language",
                            "total_pages",
                            "source_path",
                            "sha256",
                        )
                    },
                )
            else:
                clear_active_document(uid)
        cleanup_failed_upload(user_id=uid, saved_path=saved_path)
        if isinstance(exc, HTTPException):
            raise
        logger.error(
            "PDF processing failed job_id=%s category=%s", job_id, type(exc).__name__
        )
        raise HTTPException(500, "Failed to process the uploaded PDF.") from None


@router.post("/upload-pdf/{job_id}/cancel")
def cancel_upload(job_id: str, current_user: User = Depends(get_current_user)):
    try:
        job = cancel_job(current_user.id, normalize_job_id(job_id))
    except ValueError:
        job = None
    if not job:
        raise HTTPException(404, "Unknown upload job.")
    return job


@router.get("/upload-pdf/{job_id}/progress")
def upload_progress(job_id: str, current_user: User = Depends(get_current_user)):
    try:
        normalized = normalize_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    progress = get_job(current_user.id, normalized)
    if progress is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "UPLOAD_JOB_UNKNOWN",
                "message": "Upload job is not available yet or has expired.",
                "job_id": normalized,
                "retryable": True,
            },
        )
    # A worker holds the per-owner lease from admission through the final
    # job write. An unlocked lease after a restart means the job was orphaned.
    if progress.get("status") == "processing" and "completed_at" in progress:
        with (get_user_storage_dir(current_user.id) / ".ingestion.lock").open(
            "a+"
        ) as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return progress
            return fail_job(
                current_user.id,
                normalized,
                "Processing was interrupted. Check the current document or retry.",
            )
    return progress
