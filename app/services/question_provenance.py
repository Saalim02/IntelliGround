"""Bind generated questions to their persisted conversation and original evidence."""

from hashlib import sha256
import json
import unicodedata

from app.services.security.guardrails import validate_question


def normalized(text):
    return unicodedata.normalize("NFC", str(text or "")).strip()


def digest(value):
    return sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def metadata(active, question, canonical, language, chunks):
    # A PDF can be re-chunked without changing its file hash.
    version = digest(
        [
            active.get("sha256"),
            sorted(
                (int(c["chunk_id"]), int(c["page_number"]), digest(c["text"]))
                for c in chunks
            ),
        ]
    )
    semantic = normalized(canonical) or normalized(question)
    return {
        "question_id": digest([active.get("active_doc_id"), version, semantic]),
        "canonical_question": semantic,
        "question_language": language,
        "document_version": version,
    }


def resolve_saved_question(raw, text, conversation, active):
    """Client supplies only a lookup key. Ignore all client text, pages and IDs."""
    if (
        not isinstance(raw, dict)
        or not active
        or not conversation
        or not raw.get("question_id")
    ):
        return None
    if conversation.document_id != active.get("active_doc_id"):
        return None
    if getattr(
        conversation, "document_sha256", None
    ) and conversation.document_sha256 != active.get("sha256"):
        return None
    try:
        saved_panels = [json.loads(getattr(conversation, field, None) or "{}")
                        for field in ("questions_json", "topics_json", "summary_json")]
    except (ValueError, TypeError):
        return None
    saved_panels += [p["_language_source"] for p in saved_panels if isinstance(p, dict) and isinstance(p.get("_language_source"), dict)]
    items = []
    for saved in saved_panels:
        if isinstance(saved, dict):
            for field in ("questions", "topics"):
                if isinstance(saved.get(field), list):
                    items.extend(saved[field])
    for item in items:
        if (
            isinstance(item, dict)
            and item.get("question_id") == raw["question_id"]
            and item.get("document_id") == conversation.document_id
            and normalized(item.get("question")) == normalized(text)
            and item.get("answerability") == "validated"
            and item.get("document_version")
            and isinstance(item.get("canonical_question"), str)
            and validate_question(item["canonical_question"]).is_safe
        ):
            return item
    return None
