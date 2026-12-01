"""Unit tests for Pinecone storage and incremental vector indexing."""

import pytest
from langchain_core.documents import Document

from k8s_docs_qa.core.exceptions import StoreError
from tests.unit.status import print_test_status


@print_test_status
def test_pinecone_store_initialization(fake_vector_store):
    assert fake_vector_store.count() == 0
    assert fake_vector_store.list_indexed_urls() == []


@print_test_status
def test_pinecone_store_upsert_and_count(fake_vector_store):
    chunks = [
        Document(
            page_content="Pods are the smallest deployable units.",
            metadata={
                "chunk_id": "abc123456789#0000",
                "url": "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
                "section": "Pods",
            },
        ),
        Document(
            page_content="Pods contain one or more containers.",
            metadata={
                "chunk_id": "abc123456789#0001",
                "url": "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
                "section": "Pods > What is a Pod?",
            },
        ),
    ]

    fake_vector_store.upsert_page_chunks(
        page_id="abc123456789",
        normalized_url="https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
        chunks=chunks,
        fingerprint="fp_version_1",
    )

    assert fake_vector_store.count() == 2
    assert fake_vector_store.get_page_fingerprint("abc123456789") == "fp_version_1"

    # Second run with same IDs should not create duplicates
    fake_vector_store.upsert_page_chunks(
        page_id="abc123456789",
        normalized_url="https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
        chunks=chunks,
        fingerprint="fp_version_1",
    )
    assert fake_vector_store.count() == 2


@print_test_status
def test_pinecone_store_replaces_obsolete_chunks(fake_vector_store):
    # Initial 2 chunks
    initial_chunks = [
        Document(
            page_content="Old chunk 1",
            metadata={"chunk_id": "page001#0000", "url": "https://example.com/p1"},
        ),
        Document(
            page_content="Old chunk 2",
            metadata={"chunk_id": "page001#0001", "url": "https://example.com/p1"},
        ),
    ]
    fake_vector_store.upsert_page_chunks("page001", "https://example.com/p1", initial_chunks, "fp_v1")
    assert fake_vector_store.count() == 2

    # Updated page produces only 1 chunk
    replacement_chunks = [
        Document(
            page_content="New consolidated chunk",
            metadata={"chunk_id": "page001#0000", "url": "https://example.com/p1"},
        )
    ]
    fake_vector_store.upsert_page_chunks("page001", "https://example.com/p1", replacement_chunks, "fp_v2")

    # The obsolete chunk (page001#0001) should have been pruned
    assert fake_vector_store.count() == 1
    assert fake_vector_store.get_page_fingerprint("page001") == "fp_v2"


@print_test_status
def test_similarity_search_returns_cosine_score(fake_vector_store):
    chunk = Document(
        page_content="Deployments manage Pods declaratively.",
        metadata={"chunk_id": "dep001#0000", "url": "https://example.com/deploy"},
    )
    fake_vector_store.upsert_page_chunks("dep001", "https://example.com/deploy", [chunk], "fp1")

    results = fake_vector_store.similarity_search_with_score("Deployments", k=1)
    assert len(results) == 1
    doc, score = results[0]
    assert 0.0 <= score <= 1.0


@print_test_status
def test_store_rejects_an_existing_index_with_wrong_dimension(fake_vector_store):
    fake_vector_store._client.indexes.create(
        name=fake_vector_store.settings.pinecone_index_name,
        schema={
            "fields": {
                "embedding": {
                    "type": "dense_vector",
                    "dimension": 768,
                    "metric": "cosine",
                }
            }
        },
    )

    with pytest.raises(StoreError, match="expected 3072"):
        fake_vector_store.count()


@print_test_status
def test_empty_remote_namespace_does_not_skip_local_manifest_page(fake_vector_store):
    chunk = Document(
        page_content="Pods run containers.",
        metadata={"chunk_id": "pod001#0000"},
    )
    fake_vector_store.upsert_page_chunks(
        "pod001",
        "https://example.com/pods",
        [chunk],
        "fp_v1",
    )
    fake_vector_store._client.documents.records.clear()

    assert fake_vector_store.get_page_fingerprint("pod001") is None
