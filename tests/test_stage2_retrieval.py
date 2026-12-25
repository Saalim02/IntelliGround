"""Small cross-script retrieval fixtures, using only local model weights."""

import time

import pytest
from langchain_core.documents import Document

from app.services import retrieval_service as search
from app.services.document_registry_service import save_active_document
from app.services.vector_store_service import create_and_save_vectorstore
from test_stage2_languages import Q


SOURCES = {
    "en": [
        "The library is closed on Sundays.",
        "The training workshop begins at 09:17 in Room Two.",
        "Return borrowed items at the reception desk.",
    ],
    "hi": [
        "पुस्तकालय रविवार को बंद रहता है।",
        "प्रशिक्षण कार्यशाला सुबह 09:17 बजे कमरे नंबर दो में शुरू होती है।",
        "उधार ली गई किताबें स्वागत कक्ष में लौटाएं।",
    ],
    "kn": [
        "ಭಾನುವಾರ ಗ್ರಂಥಾಲಯ ಮುಚ್ಚಿರುತ್ತದೆ.",
        "ತರಬೇತಿ ಕಾರ್ಯಾಗಾರವು ಬೆಳಿಗ್ಗೆ 09:17 ಕ್ಕೆ ಎರಡನೇ ಕೊಠಡಿಯಲ್ಲಿ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ.",
        "ಎರವಲು ಪಡೆದ ಪುಸ್ತಕಗಳನ್ನು ಸ್ವಾಗತ ಕಚೇರಿಗೆ ಹಿಂದಿರುಗಿಸಿ.",
    ],
}


@pytest.mark.parametrize(
    "doc,query,output",
    [
        ("en", "kn", "en"),
        ("kn", "en", "hi"),
        ("hi", "ta", "ml"),
        ("en", "ml", "pa"),
        ("en", "hi", "ml"),
    ],
)
def test_local_multilingual_e5(monkeypatch, doc, query, output):
    from huggingface_hub import try_to_load_from_cache
    from app.services.embedding_service import EMBEDDING_MODEL_NAME

    if not isinstance(try_to_load_from_cache(EMBEDDING_MODEL_NAME, "config.json"), str):
        pytest.skip("Local E5 snapshot unavailable")
    from app.services.rag_orchestration_service import run_document_query
    from app.models.query_models import QueryRequest
    from test_intent_orchestration import _dependencies
    from types import SimpleNamespace

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from app.services.reranker_service import CrossEncoderReranker

    reranker = CrossEncoderReranker(enabled=False)
    monkeypatch.setattr(search, "get_reranker", lambda: reranker)
    uid = 836211
    key = f"fixture-{doc}-{query}"
    docs = [
        Document(
            page_content=t,
            metadata=dict(
                doc_id=key, file_name="source.pdf", chunk_id=i, page_number=i
            ),
        )
        for i, t in enumerate(SOURCES[doc], 1)
    ]
    create_and_save_vectorstore(docs, uid, key)
    save_active_document(key, "source.pdf", uid, evidence_language=doc, sha256=key)
    for _ in range(2):
        started = time.perf_counter()
        result = search.retrieve_relevant_chunks(Q[query], uid)
        print(
            doc,
            query,
            round((time.perf_counter() - started) * 1000, 2),
            result["retrieved_chunks"][0]["page_number"],
        )
        assert result["retrieved_chunks"][0]["text"] == SOURCES[doc][1]
    captured = {}
    deps = _dependencies(captured)
    deps.update(
        retrieve_relevant_chunks=search.retrieve_relevant_chunks,
        get_active_document=search.get_active_document,
    )
    response = run_document_query(
        QueryRequest(question=Q[query], response_language=output),
        SimpleNamespace(id=uid),
        dependencies=deps,
    )
    assert response["response_language"] == output
    assert (
        response["evidence"][0]["chunk_id"] == 2
        and response["evidence"][0]["page_number"] == 2
    )
    assert response["evidence"][0]["snippet"] == SOURCES[doc][1]
