"""Integration tests for FastAPI endpoints, request validation, headers, and error contracts."""

from unittest.mock import MagicMock
from fastapi.testclient import TestClient
import pytest
from langchain_core.documents import Document

from k8s_docs_qa.api.routes.ask import get_ask_controller
from k8s_docs_qa.api.routes.health import get_health_controller
from k8s_docs_qa.api.services.api_service import APIService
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
    assert len(body["sources"]) == 1
    assert body["sources"][0]["url"] == "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"


def test_ask_validation_error_short_question(api_test_client):
    # Question with < 3 characters after strip
    response = api_test_client.post(
        "/ask",
        json={"question": "hi"},
    )
    assert response.status_code == 422
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "invalid_request"
    assert "request_id" in body["error"]


def test_ask_validation_error_invalid_top_k(api_test_client):
    # top_k must be between 1 and 10
    response = api_test_client.post(
        "/ask",
        json={"question": "What is a Pod?", "top_k": 25},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "invalid_request"
