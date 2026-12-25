"""Small process-local cache for independently accepted, document-only panels."""

from collections import OrderedDict
from copy import deepcopy
from threading import Lock
from time import monotonic

from app.core.config import EVALUATION_MODEL
from app.services.bm25_service import SPARSE_INDEX_FILENAME
from app.services.document_registry_service import get_active_document
from app.services.llm.provider_factory import ProviderSettings
from app.services.performance_service import measure
from app.services.user_storage_service import get_user_storage_dir

_cache = OrderedDict()
_guard = Lock()
_locks = [Lock() for _ in range(32)]


def _version(uid, doc):
    active = get_active_document(uid) or {}
    if not doc or not active.get("sha256") or doc != active.get("active_doc_id"):
        return None
    path = get_user_storage_dir(uid) / "vectorstores" / doc / SPARSE_INDEX_FILENAME
    try:
        stat = path.stat()
    except OSError:
        return None
    return (
        uid,
        doc,
        active["sha256"],
        active.get("active_filename"),
        active.get("evidence_language"),
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        ProviderSettings.from_env(),
        EVALUATION_MODEL,
    )


def validated_panel(uid, doc, language, length, kind, generate):
    """Routes authorize first and persist a private copy in each caller's conversation.

    These operations use no chat history. Never cache answers, generated errors,
    conversation IDs, credentials or unreviewed provider drafts.
    """
    version = _version(uid, doc)
    if version is None:
        return generate()
    key = (version, language, length, "questions" if kind == "questions" else "summary")
    with _locks[hash(key) % len(_locks)]:
        if _version(uid, doc) != version:
            raise ValueError("Document changed during generation.")
        with _guard:
            expires, cached = _cache.get(key, (0, None))
            if kind == "topics" and (
                not cached or expires <= monotonic() or not cached.get("topics")
            ):
                key = (*key[:-1], kind)
                expires, cached = _cache.get(key, (0, None))
            if (
                cached
                and expires > monotonic()
                and (kind != "topics" or cached.get("topics"))
            ):
                _cache.move_to_end(key)
            else:
                cached = None
        if cached:
            with measure("panel.cache_hit", user_id=uid, document_id=doc):
                if kind == "topics":
                    cached = {
                        k: v
                        for k, v in cached.items()
                        if k
                        in {
                            "status",
                            "active_document",
                            "response_language",
                            "response_length",
                            "topics",
                            "unsupported_items",
                            "message",
                        }
                    }
                return deepcopy(cached)
        with measure("panel.cache_miss", user_id=uid, document_id=doc):
            result = generate()
        if _version(uid, doc) != version:
            raise ValueError("Document changed during generation.")
        if (
            result.get("status") == "success"
            and result.get("response_language") == language
            and result.get("response_length") == length
        ):
            with _guard:
                cache_key = (*key[:-1], kind)
                _cache[cache_key] = (monotonic() + 600, deepcopy(result))
                _cache.move_to_end(cache_key)
                while len(_cache) > 64:
                    _cache.popitem(last=False)
        return result


def rendered_panel(uid, doc, language, source_digest, generate):
    version = _version(uid, doc)
    if version is None:
        raise ValueError("Document version unavailable.")
    key = (version, "render", source_digest, language)
    with _locks[hash(key) % len(_locks)]:
        with _guard:
            expires, cached = _cache.get(key, (0, None))
            if cached is not None and expires > monotonic():
                _cache.move_to_end(key)
                return deepcopy(cached)
        result = generate()
        if _version(uid, doc) != version:
            raise ValueError("Document changed during rendering.")
        with _guard:
            _cache[key] = (monotonic() + 600, deepcopy(result))
            _cache.move_to_end(key)
            while len(_cache) > 64:
                _cache.popitem(last=False)
        return result
