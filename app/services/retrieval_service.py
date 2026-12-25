"""User-scoped dense + sparse retrieval with optional reranking."""

from __future__ import annotations

import os
from contextvars import copy_context
import time
import logging
from copy import deepcopy
from functools import lru_cache
from itertools import zip_longest
from weakref import ref
from concurrent.futures import ThreadPoolExecutor

from app.services.bm25_service import document_identity
from app.services.document_registry_service import get_active_document
from app.services.rrf_service import reciprocal_rank_fusion
from app.services.reranker_service import get_reranker
from app.services.vector_store_service import load_sparse_vectorstore, load_vectorstore, vectorstore_read_lock
from app.services.embedding_service import embed_query_cached, _embedding_identity
from app.services.performance_service import measure

DENSE_CANDIDATE_COUNT = int(os.getenv("DENSE_CANDIDATE_COUNT", "20"))
SPARSE_CANDIDATE_COUNT = int(os.getenv("SPARSE_CANDIDATE_COUNT", "20"))
RRF_CONSTANT = int(os.getenv("RRF_CONSTANT", "60"))
RRF_CANDIDATE_LIMIT = int(os.getenv("RRF_CANDIDATE_LIMIT", "30"))
RERANKER_CANDIDATE_LIMIT = int(os.getenv("RERANKER_CANDIDATE_LIMIT", "20"))
FINAL_EVIDENCE_COUNT = int(os.getenv("FINAL_EVIDENCE_COUNT", "6"))

logger = logging.getLogger(__name__)
_search_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hybrid-retrieval")


def _load_document_vectorstore(user_id: int, document_id: str):
    try:
        store = load_vectorstore(user_id, document_id=document_id)
    except TypeError:
        # Compatibility for older injected test/adaptor loaders.
        return load_vectorstore(user_id)
    return store


def _load_document_sparse_store(user_id: int, document_id: str):
    try:
        store = load_sparse_vectorstore(user_id, document_id=document_id)
    except TypeError:
        return load_sparse_vectorstore(user_id)
    return store


def get_dynamic_top_k(total_chunks: int) -> int:
    if total_chunks < 50:
        return 3
    if total_chunks < 200:
        return 4
    if total_chunks < 500:
        return 5
    return 6


def get_confidence_label(best_score: float) -> str:
    """Legacy FAISS-distance policy retained only for dense-only indexes."""
    if best_score < 1.30:
        return "high"
    if best_score < 1.60:
        return "medium"
    return "low"




def _active(result: dict, active_doc: dict) -> bool:
    """Accept only chunks belonging to the user's active document."""

    metadata = result.get("metadata") or {}

    expected_doc_id = active_doc.get("active_doc_id")
    expected_filename = active_doc.get("active_filename")

    if not expected_doc_id or not expected_filename:
        return False

    return (
        metadata.get("doc_id") == expected_doc_id
        and metadata.get("file_name") == expected_filename
    )


def _as_result(document, score: float, *, distance: bool = False) -> dict:
    metadata = dict(document.metadata)
    return {"identity": document_identity(metadata, document.page_content),
            "text": document.page_content, "metadata": metadata,
            "dense_score": None if distance else float(score),
            "distance": float(score) if distance else None}


def _chunk(result: dict, score: float) -> dict:
    metadata = result.get("metadata", {})
    chunk = {"chunk_id": metadata.get("chunk_id"), "file_name": metadata.get("file_name"),
             "page_number": metadata.get("page_number"), "text": result.get("text", ""),
             "score": float(score)}
    for field in ("doc_id", "source", "page_chunk_id", "paragraph_ids", "start_char", "end_char",
                  "page_language", "page_language_confidence", "language", "language_confidence"):
        chunk[field] = metadata.get(field)
    return chunk


def _empty(active_filename, message, *, timings=None):
    return {"status": "error", "active_document": active_filename, "retrieved_chunks": [],
            "confidence": "low", "best_score": None, "average_score": None,
            "message": message, "dense_candidate_count": 0, "sparse_candidate_count": 0,
            "fused_candidate_count": 0, "reranked_candidate_count": 0,
            "retrieval_stage_timings": timings or {}, "reranker_enabled": False,
            "reranker_status": "not_run"}


def _log_retrieval_stage(stage: str, results: list[dict], *, query: str, limit: int = 10) -> None:
    """Record enough ranked evidence to diagnose multilingual retrieval loss."""
    logger.info(
        "qa retrieval trace stage=%s query_length=%d result_count=%d top=%s",
        stage,
        len(query),
        len(results),
        [
            {
                "rank": rank,
                "chunk_id": item.get("metadata", {}).get("chunk_id"),
                "page": item.get("metadata", {}).get("page_number"),
                "score": item.get("distance", item.get("dense_score", item.get("rrf_score", item.get("reranker_score")))),
            }
            for rank, item in enumerate(results[:limit], start=1)
        ],
    )


@lru_cache(maxsize=128)
def _ranked_candidates(scope, index, method, query, limit):
    """Index loaders replace immutable objects on version changes.

    Weak references prevent cached rankings from keeping large indexes alive.
    Scope includes the owner, document, PDF hash and embedding configuration.
    Fusion and reranking always run with the current settings.
    """
    store = index()
    if method == "sparse":
        return store.search(query, limit)
    if hasattr(store, "similarity_search_with_score_by_vector"):
        return store.similarity_search_with_score_by_vector(list(embed_query_cached(query, scope)), limit)
    return store.similarity_search_with_score(query, limit)


def _merge_searches(futures, method, failures):
    # Interleave equal ranks so expansion candidates can survive the RRF cutoff.
    rankings = []
    for future in futures:
        try:
            rankings.append(future.result())
        except Exception as exc:
            logger.warning("retrieval branch=%s error=%s", method, type(exc).__name__)
            failures.append(method)
    return [item for row in zip_longest(*rankings) for item in row if item is not None]


def retrieve_relevant_chunks(
    query: str,
    user_id: int | None = None,
    query_variants: list[str] | None = None,
):
    active_doc = get_active_document(user_id)
    if not active_doc:
        return _empty(None, "No active PDF uploaded.")
    active_filename = active_doc["active_filename"]
    with vectorstore_read_lock(user_id, active_doc["active_doc_id"]):
        with measure("qa.dense_index_load"):
            dense_store = _load_document_vectorstore(user_id, active_doc["active_doc_id"])
        total_chunks = len(dense_store.docstore._dict) if dense_store is not None else 0
        legacy_top_k = get_dynamic_top_k(total_chunks)
        with measure("qa.bm25_index_load"):
            sparse_store = _load_document_sparse_store(user_id, active_doc["active_doc_id"])
    if dense_store is None and sparse_store is None:
        return _empty(active_filename, "Vector store is empty.")
    scope = (user_id, active_doc["active_doc_id"], active_filename, active_doc.get("sha256"), _embedding_identity())
    failures = []
    timings = {}
    dense_k = DENSE_CANDIDATE_COUNT if sparse_store else legacy_top_k
    queries = [query]
    for variant in query_variants or []:
        if variant and variant not in queries:
            queries.append(variant)

    if sparse_store is not None:
        stage_times = {}

        def dense_search(search_query):
            started = time.perf_counter()
            with measure("qa.dense_retrieval"):
                result = deepcopy(_ranked_candidates(scope, ref(dense_store), "dense", search_query, dense_k))
            stage_times["dense_ms"] = round((time.perf_counter() - started) * 1000, 3)
            return [
                (document, score, search_query)
                for document, score in result
            ]

        def sparse_search(search_query):
            started = time.perf_counter()
            with measure("qa.bm25_retrieval"):
                result = deepcopy(_ranked_candidates(scope, ref(sparse_store), "sparse", search_query, SPARSE_CANDIDATE_COUNT))
            stage_times["sparse_ms"] = round((time.perf_counter() - started) * 1000, 3)
            return [
                {**item, "_retrieval_query": search_query}
                for item in result
            ]

        dense_futures = [_search_pool.submit(copy_context().run, dense_search, q) for q in queries if dense_store is not None]
        sparse_futures = [_search_pool.submit(copy_context().run, sparse_search, q) for q in queries]
        dense_pairs = _merge_searches(dense_futures, "dense", failures)
        sparse_raw = _merge_searches(sparse_futures, "sparse", failures)
    else:
        started = time.perf_counter()
        with measure("qa.dense_retrieval"):
            dense_pairs = []
            for search_query in queries:
                if hasattr(dense_store, "similarity_search_with_score_by_vector"):
                    dense_pairs.extend(
                        (document, score, search_query)
                        for document, score in dense_store.similarity_search_with_score_by_vector(
                            list(embed_query_cached(search_query, scope)), k=dense_k,
                        )
                    )
                else:
                    dense_pairs.extend(
                        (document, score, search_query)
                        for document, score in dense_store.similarity_search_with_score(search_query, k=dense_k)
                    )
        dense_duration_ms = round((time.perf_counter() - started) * 1000, 3)
        sparse_raw = []
        stage_times = {"dense_ms": dense_duration_ms}
    if logger.isEnabledFor(logging.INFO):
        stats = _ranked_candidates.cache_info()
        logger.info("retrieval ranking cache hits=%d misses=%d size=%d",stats.hits,stats.misses,stats.currsize)
    timings.update(stage_times)
    timings.setdefault("sparse_ms", 0.0)
    dense_by_identity = {}
    for document, distance, search_query in dense_pairs:
        result = _as_result(document, distance, distance=True)
        result["_retrieval_query"] = search_query
        if _active(result, active_doc):
            dense_by_identity.setdefault(result["identity"], result)
    dense_results = list(dense_by_identity.values())
    for search_query in queries:
        _log_retrieval_stage(
            "dense", [result for result in dense_results if result.get("_retrieval_query") == search_query],
            query=search_query,
        )
    _log_retrieval_stage("dense_merged", dense_results, query=" | ".join(queries))

    if sparse_store is None:
        if not dense_results:
            return _empty(active_filename, "Answer not found in uploaded PDF.", timings=timings)
        chunks = [_chunk(result, result["distance"]) for result in dense_results[:legacy_top_k]]
        scores = [item["score"] for item in chunks]
        return {"status": "success", "active_document": active_filename, "top_k_used": legacy_top_k,
                "retrieved_chunks": chunks, "confidence": get_confidence_label(min(scores)),
                "best_score": round(min(scores), 4), "average_score": round(sum(scores) / len(scores), 4),
                "message": "Relevant chunks retrieved successfully.", "dense_candidate_count": len(dense_results),
                "sparse_candidate_count": 0, "fused_candidate_count": len(chunks),
                "reranked_candidate_count": 0, "retrieval_stage_timings": timings,
                "reranker_enabled": False, "reranker_status": "not_run"}

    sparse_results = [item for item in sparse_raw if _active(item, active_doc)]
    for search_query in queries:
        _log_retrieval_stage(
            "sparse", [item for item in sparse_results if item.get("_retrieval_query") == search_query],
            query=search_query,
        )
    _log_retrieval_stage("sparse_merged", sparse_results, query=" | ".join(queries))
    start = time.perf_counter()
    with measure("qa.rrf_fusion"):
        fused = reciprocal_rank_fusion(dense_results, sparse_results, k=RRF_CONSTANT, candidate_limit=RRF_CANDIDATE_LIMIT)
    _log_retrieval_stage("rrf", fused, query=" | ".join(queries))
    timings["rrf_ms"] = round((time.perf_counter() - start) * 1000, 3)
    reranker = get_reranker()
    start = time.perf_counter()
    with measure("qa.reranking"):
        rerank_queries = [query, *(query_variants or [])]
        if len({item for item in rerank_queries if item}) > 1 and hasattr(reranker, "rerank_queries"):
            reranked, reranker_status = reranker.rerank_queries(
                rerank_queries, fused[:RERANKER_CANDIDATE_LIMIT], FINAL_EVIDENCE_COUNT,
            )
        else:
            reranked, reranker_status = reranker.rerank(query, fused[:RERANKER_CANDIDATE_LIMIT], FINAL_EVIDENCE_COUNT)
    _log_retrieval_stage("reranked", reranked, query=" | ".join(query_variants or [query]))
    timings["reranker_ms"] = round((time.perf_counter() - start) * 1000, 3)
    if not reranked and (failures or dense_store is None):
        return _empty(active_filename, "Retrieval unavailable.", timings=timings)
    if not reranked:
        return _empty(active_filename, "Answer not found in uploaded PDF.", timings=timings)
    score_key = "reranker_score" if reranker_status == "enabled_success" else "rrf_score"
    chunks = [_chunk(result, result[score_key]) for result in reranked[:FINAL_EVIDENCE_COUNT]]
    scores = [item["score"] for item in chunks]
    return {"status": "success", "active_document": active_filename, "top_k_used": FINAL_EVIDENCE_COUNT,
            "retrieved_chunks": chunks, "confidence": "medium", "best_score": round(max(scores), 4),
            "average_score": round(sum(scores) / len(scores), 4),
            "message": "Relevant chunks retrieved successfully.", "dense_candidate_count": len(dense_results),
            "sparse_candidate_count": len(sparse_results), "fused_candidate_count": len(fused),
            "reranked_candidate_count": len(reranked), "retrieval_stage_timings": timings,
            "reranker_enabled": reranker.enabled, "reranker_status": reranker_status}


def suggestion_evidence(user_id, active, suggestion):
    """Re-read exact cited records, checking both document and index content."""
    from app.services.question_provenance import metadata

    if not suggestion or not active or suggestion.get("document_id") != active.get("active_doc_id"):
        return []
    ids = suggestion.get("supporting_chunk_ids")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 24 or not all(type(x) is int for x in ids):
        return []
    try:
        with vectorstore_read_lock(user_id, active["active_doc_id"]):
            index = _load_document_sparse_store(user_id, active["active_doc_id"])
            if index is None:
                return []
            wanted = set(ids)
            records = {r.metadata["chunk_id"]:r for r in index.records
                       if r.metadata.get("chunk_id") in wanted and _active({"metadata":r.metadata}, active)}
            if set(records) != wanted:
                return []
            chunks = [_chunk({"metadata":records[i].metadata, "text": records[i].text}, 0.0)
                      for i in dict.fromkeys(ids)]
            identity = metadata(active, suggestion["question"], suggestion["canonical_question"],
                                suggestion["question_language"], chunks)
            if any(suggestion.get(key) != value for key,value in identity.items()):
                return []
            return chunks
    except (ValueError, TypeError, KeyError, OSError):
        return []
