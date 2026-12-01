"""Integration tests for FastAPI endpoints, request validation, headers, and error contracts."""

from unittest.mock import MagicMock
from fastapi.testclient import TestClient
import pytest
from langchain_core.documents import Document

from k8s_docs_qa.api.routes.ask import get_ask_controller
from k8s_docs_qa.api.routes.health import get_health_controller
from k8s_docs_qa.api.services.api_service import APIService
from k8s_docs_qa.core.exceptions import LLMError, StoreError
from k8s_docs_qa.models.response_model import LLMAnswer
from k8s_docs_qa.rag.generator import GroqGenerator
from k8s_docs_qa.rag.rag_service import RAGService
from k8s_docs_qa.rag.retriever import DocumentRetriever
from main import app
from tests.conftest import FakeStructuredGroqLLM


@pytest.fixture
def api_test_client(test_settings, fake_vector_store):
    # Seed the vector store with a sample chunk
    chunk = Document(
        page_content="A Pod is the smallest deployable unit in Kubernetes.",
        metadata={
            "chunk_id": "pod001#0000",
            "url": "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
            "title": "Pods",
            "section": "Pods",
            "heading_id": "what-is-a-pod",
        },
    )
    fake_vector_store.upsert_page_chunks(
        page_id="pod001",
        normalized_url="https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
        chunks=[chunk],
        fingerprint="fp_test",
    )

    retriever = DocumentRetriever(vector_store=fake_vector_store, settings=test_settings)
    retriever.settings.min_score = 0.0

    fake_llm = FakeStructuredGroqLLM(
        canned_answer=LLMAnswer(
            answerable=True,
            answer="A Pod is the smallest deployable unit in Kubernetes.",
            used=[1],
        )
    )
    generator = GroqGenerator(settings=test_settings, llm=fake_llm)
    rag_service = RAGService(settings=test_settings, retriever=retriever, generator=generator)
    api_service = APIService(settings=test_settings, rag_service=rag_service, vector_store=fake_vector_store)

    from k8s_docs_qa.api.controllers.ask_controller import AskController
    from k8s_docs_qa.api.controllers.health_controller import HealthController

    app.dependency_overrides[get_ask_controller] = lambda: AskController(api_service=api_service)
    app.dependency_overrides[get_health_controller] = lambda: HealthController(api_service=api_service)

    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()


def test_healthz_endpoint(api_test_client):
    response = api_test_client.get("/healthz")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_readyz_endpoint(api_test_client):
    response = api_test_client.get("/readyz")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["total_documents"] >= 1


def test_ask_successful_response_and_request_id(api_test_client):
    response = api_test_client.post(
        "/ask",
        json={"question": "What is a Kubernetes Pod?", "top_k": 3},
        headers={"X-Request-ID": "test-req-123"},
    )
    assert response.status_code == 200
    assert response.headers.get("X-Request-ID") == "test-req-123"

    body = response.json()
    assert body["refused"] is False
    assert "smallest deployable unit" in body["answer"]
    assert body["refusal_reason"] is None
    assert len(body["sources"]) == 1
    assert body["sources"][0]["url"] == "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"
    assert response.headers.get("X-Process-Time-Ms") is not None


def test_ask_trims_for_processing_but_echoes_original_question(api_test_client):
    question = "  What is a Kubernetes Pod?  "
    response = api_test_client.post(
        "/ask",
        json={"question": question},
    )

    assert response.status_code == 200
    assert response.json()["question"] == question
    assert response.json()["refused"] is False


def test_ask_validation_error_short_question(api_test_client):
    # Question with < 3 characters after strip
    response = api_test_client.post(
        "/ask",
        json={"question": "hi"},
    )
    assert response.status_code == 422
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "INVALID_INPUT"
    assert body["error"]["message"] == "Invalid question or top_k parameter."
    assert response.headers["X-Request-ID"] == body["error"]["request_id"]
    assert "at least 3 characters" in body["error"]["details"]


def test_ask_validation_error_invalid_top_k(api_test_client):
    # top_k must be between 1 and 10
    response = api_test_client.post(
        "/ask",
        json={"question": "What is a Pod?", "top_k": 25},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "INVALID_INPUT"
    assert response.headers["X-Request-ID"] == body["error"]["request_id"]


def test_ask_refusal_uses_consistent_success_schema(api_test_client):
    controller = app.dependency_overrides[get_ask_controller]()
    controller.api_service.rag_service.retriever.settings.min_score = 0.999

    response = api_test_client.post(
        "/ask",
        json={"question": "Who is the Prime Minister of India?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "question": "Who is the Prime Minister of India?",
        "refused": True,
        "answer": None,
        "refusal_reason": "no_relevant_content",
        "sources": [],
    }


def test_pinecone_failure_is_sanitized_and_has_request_id(api_test_client, monkeypatch):
    controller = app.dependency_overrides[get_ask_controller]()
    monkeypatch.setattr(
        controller.api_service.rag_service.retriever.vector_store,
        "count",
        MagicMock(side_effect=StoreError("private backend detail")),
    )

    response = api_test_client.post(
        "/ask",
        json={"question": "What is a Kubernetes Pod?"},
    )

    assert response.status_code == 503
    body = response.json()["error"]
    assert body["code"] == "VECTOR_DATABASE_UNAVAILABLE"
    assert body["message"] == "Pinecone is unavailable or the index is not initialized."
    assert body["details"] is None
    assert "private backend detail" not in response.text
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_empty_pinecone_index_is_distinct_from_question_refusal(api_test_client, monkeypatch):
    controller = app.dependency_overrides[get_ask_controller]()
    monkeypatch.setattr(controller.api_service.rag_service.retriever.vector_store, "count", lambda: 0)

    response = api_test_client.post(
        "/ask",
        json={"question": "Who is the Prime Minister of India?"},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "VECTOR_DATABASE_UNAVAILABLE"
    assert "no indexed vectors" in response.json()["error"]["details"]


def test_groq_failure_returns_502_without_internal_details(api_test_client, monkeypatch):
    controller = app.dependency_overrides[get_ask_controller]()
    monkeypatch.setattr(
        controller.api_service.rag_service.generator,
        "generate_answer",
        MagicMock(side_effect=LLMError("provider detail")),
    )

    response = api_test_client.post(
        "/ask",
        json={"question": "What is a Kubernetes Pod?"},
    )

    assert response.status_code == 502
    body = response.json()["error"]
    assert body["code"] == "LLM_GENERATION_FAILED"
    assert body["details"] is None
    assert "provider detail" not in response.text
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_unexpected_error_is_sanitized_and_has_request_id(api_test_client, monkeypatch):
    controller = app.dependency_overrides[get_ask_controller]()
    monkeypatch.setattr(
        controller.api_service.rag_service,
        "answer_question",
        MagicMock(side_effect=RuntimeError("private exception text")),
    )

    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/ask",
        json={"question": "What is a Kubernetes Pod?"},
    )

    assert response.status_code == 500
    body = response.json()["error"]
    assert body["code"] == "INTERNAL_SERVER_ERROR"
    assert body["details"] is None
    assert "private exception text" not in response.text
    assert response.headers["X-Request-ID"] == body["request_id"]
    assert response.headers.get("X-Process-Time-Ms") is not None


def test_swagger_documents_nullable_response_and_error_contracts(api_test_client):
    schema = api_test_client.get("/openapi.json").json()
    ask = schema["paths"]["/ask"]["post"]
    responses = ask["responses"]
    assert {"200", "422", "500", "502", "503"}.issubset(responses)

    answer_schema = schema["components"]["schemas"]["AskResponse"]["properties"]["answer"]
    refusal_schema = schema["components"]["schemas"]["AskResponse"]["properties"]["refusal_reason"]
    assert any(option.get("type") == "null" for option in answer_schema["anyOf"])
    assert any(option.get("type") == "null" for option in refusal_schema["anyOf"])
    assert "answered" in responses["200"]["content"]["application/json"]["examples"]
    assert "refused" in responses["200"]["content"]["application/json"]["examples"]
