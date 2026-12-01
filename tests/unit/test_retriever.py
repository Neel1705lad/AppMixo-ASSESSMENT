"""Unit tests for DocumentRetriever thresholding and excerpt numbering."""

import pytest
from langchain_core.documents import Document

from k8s_docs_qa.rag.retriever import DocumentRetriever
from tests.unit.status import print_test_status


@print_test_status
def test_retriever_filters_below_min_score(test_settings, fake_vector_store):
    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)

    # Insert a chunk
    chunk = Document(
        page_content="ConfigMaps store non-confidential configuration values.",
        metadata={"chunk_id": "cfg001#0000", "url": "https://example.com/cfg", "section": "ConfigMaps"},
    )
    fake_vector_store.upsert_page_chunks("cfg001", "https://example.com/cfg", [chunk], "fp_cfg")

    # With high min_score (e.g. 0.999), it may be filtered out
    excerpts_high = retriever.retrieve("completely unrelated recipe for pasta", top_k=5, min_score=0.99)
    assert len(excerpts_high) == 0

    # With low min_score (0.0), it should be included and numbered 1
    excerpts_low = retriever.retrieve("ConfigMaps", top_k=5, min_score=0.0)
    assert len(excerpts_low) == 1
    assert excerpts_low[0].index == 1
    assert excerpts_low[0].document.page_content == chunk.page_content
