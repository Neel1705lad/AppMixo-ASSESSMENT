"""Unit tests for RAGService citation validation, evidence checks, and refusal reasons."""

import pytest
from langchain_core.documents import Document

from k8s_docs_qa.core.exceptions import IndexEmptyError
from k8s_docs_qa.models.response_model import LLMAnswer
from k8s_docs_qa.rag.generator import GroqGenerator
from k8s_docs_qa.rag.rag_service import RAGService
from k8s_docs_qa.rag.retriever import DocumentRetriever
from tests.conftest import FakeStructuredGroqLLM
from tests.unit.status import print_test_status


@print_test_status
def test_rag_service_empty_index_raises_error(test_settings, fake_vector_store):
    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)
    rag_service = RAGService(settings=test_settings, retriever=retriever)

    with pytest.raises(IndexEmptyError):
        rag_service.answer_question("What is a Pod?")


@print_test_status
def test_rag_service_no_relevant_chunks_refusal(test_settings, fake_vector_store):
    chunk = Document(
        page_content="ConfigMaps store configuration data.",
        metadata={"chunk_id": "cfg#0", "url": "https://example.com/cfg", "section": "ConfigMaps"},
    )
    fake_vector_store.upsert_page_chunks("cfg", "https://example.com/cfg", [chunk], "fp")
    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)
    # Set high min_score so query is filtered out
    retriever.settings.min_score = 0.999
    rag_service = RAGService(settings=test_settings, retriever=retriever)

    resp = rag_service.answer_question("What is a Pod?")
    assert resp.refused is True
    assert resp.refusal_reason == "no_relevant_content"
    assert resp.sources == []


@print_test_status
def test_rag_service_llm_unanswerable_refusal(test_settings, fake_vector_store):
    chunk = Document(
        page_content="Deployments manage pods.",
        metadata={"chunk_id": "dep#0", "url": "https://example.com/dep", "section": "Deployments"},
    )
    fake_vector_store.upsert_page_chunks("dep", "https://example.com/dep", [chunk], "fp")
    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)
    retriever.settings.min_score = 0.0

    fake_llm = FakeStructuredGroqLLM(
        canned_answer=LLMAnswer(answerable=False, answer="Not found in excerpts.", used=[])
    )
    generator = GroqGenerator(settings=test_settings, llm=fake_llm)
    rag_service = RAGService(settings=test_settings, retriever=retriever, generator=generator)

    resp = rag_service.answer_question("Explain RBAC configuration.")
    assert resp.refused is True
    assert resp.refusal_reason == "no_relevant_content"


@print_test_status
def test_rag_service_invalid_excerpt_ids_refusal(test_settings, fake_vector_store):
    chunk = Document(
        page_content="Pods are units of execution.",
        metadata={"chunk_id": "pod#0", "url": "https://example.com/pod", "section": "Pods"},
    )
    fake_vector_store.upsert_page_chunks("pod", "https://example.com/pod", [chunk], "fp")
    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)
    retriever.settings.min_score = 0.0

    # LLM hallucinates an invalid excerpt ID 999
    fake_llm = FakeStructuredGroqLLM(
        canned_answer=LLMAnswer(answerable=True, answer="A Pod runs containers.", used=[999])
    )
    generator = GroqGenerator(settings=test_settings, llm=fake_llm)
    rag_service = RAGService(settings=test_settings, retriever=retriever, generator=generator)

    resp = rag_service.answer_question("What is a Pod?")
    assert resp.refused is True
    assert resp.refusal_reason == "invalid_supporting_evidence"
    assert resp.sources == []


@print_test_status
def test_rag_service_builds_sources_strictly_from_metadata(test_settings, fake_vector_store):
    chunk = Document(
        page_content="Pods run containers.",
        metadata={
            "chunk_id": "pod#0",
            "url": "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
            "title": "Pods",
            "section": "Pods > Overview",
            "heading_id": "overview",
        },
    )
    fake_vector_store.upsert_page_chunks("pod", "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/", [chunk], "fp")
    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)
    retriever.settings.min_score = 0.0

    fake_llm = FakeStructuredGroqLLM(
        canned_answer=LLMAnswer(
            answerable=True,
            answer="A Pod is the smallest deployable unit.",
            used=[1],
        )
    )
    generator = GroqGenerator(settings=test_settings, llm=fake_llm)
    rag_service = RAGService(settings=test_settings, retriever=retriever, generator=generator)

    resp = rag_service.answer_question("What is a Pod?")
    assert resp.refused is False
    assert resp.answer == "A Pod is the smallest deployable unit."
    assert len(resp.sources) == 1
    src = resp.sources[0]
    assert src.url == "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"
    assert src.title == "Pods"
    assert src.section == "Pods > Overview"


@print_test_status
def test_rag_service_deduplicates_same_page_and_section(test_settings, fake_vector_store):
    url = "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"
    chunks = [
        Document(
            page_content="Pods share a network namespace.",
            metadata={
                "chunk_id": "pod#0000",
                "url": url,
                "title": "Pods",
                "section": "Pods > Networking",
                "heading_id": "networking",
            },
        ),
        Document(
            page_content="Pods share storage volumes.",
            metadata={
                "chunk_id": "pod#0001",
                "url": url,
                "title": "Pods",
                "section": "Pods > Networking",
                "heading_id": "networking",
            },
        ),
    ]
    fake_vector_store.upsert_page_chunks("pod", url, chunks, "fp")
    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)
    retriever.settings.min_score = 0.0
    generator = GroqGenerator(
        settings=test_settings,
        llm=FakeStructuredGroqLLM(
            canned_answer=LLMAnswer(
                answerable=True,
                answer="Pods share networking and storage.",
                used=[1, 2],
            )
        ),
    )
    service = RAGService(settings=test_settings, retriever=retriever, generator=generator)

    response = service.answer_question("What do Pods share?")

    assert response.refused is False
    assert len(response.sources) == 1
    assert response.sources[0].url == url
    assert response.sources[0].score >= 0.0


@print_test_status
def test_rag_service_refuses_when_cited_chunk_has_incomplete_source_metadata(
    test_settings,
    fake_vector_store,
):
    chunk = Document(
        page_content="Pods share storage.",
        metadata={"chunk_id": "pod#0000", "url": "https://example.com/pods"},
    )
    fake_vector_store.upsert_page_chunks(
        "pod",
        "https://example.com/pods",
        [chunk],
        "fp",
    )
    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)
    retriever.settings.min_score = 0.0
    generator = GroqGenerator(
        settings=test_settings,
        llm=FakeStructuredGroqLLM(
            canned_answer=LLMAnswer(
                answerable=True,
                answer="Pods share storage.",
                used=[1],
            )
        ),
    )
    service = RAGService(settings=test_settings, retriever=retriever, generator=generator)

    response = service.answer_question("What do Pods share?")

    assert response.refused is True
    assert response.refusal_reason == "invalid_supporting_evidence"
    assert response.sources == []
