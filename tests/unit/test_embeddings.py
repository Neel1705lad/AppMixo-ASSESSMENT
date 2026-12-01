"""Unit tests for Google Gemini embedding requests and response validation."""

from types import ModuleType
import sys
from unittest.mock import MagicMock

import pytest

from k8s_docs_qa.core.exceptions import EmbeddingError
from k8s_docs_qa.embeddings.google_embedding_service import GoogleEmbeddingService
from tests.unit.status import print_test_status


@print_test_status
def test_embeddings_use_document_format_and_query_method(test_settings):
    client = MagicMock(
        embed_documents=MagicMock(return_value=[[0.1] * 3072]),
        embed_query=MagicMock(return_value=[0.2] * 3072),
    )
    embeddings = GoogleEmbeddingService(settings=test_settings, client=client)

    documents = embeddings.embed_documents(["  Pod details  "], titles=["  Kubernetes Pods "])
    query = embeddings.embed_query("What is a Pod?")

    assert len(documents) == 1
    assert len(documents[0]) == 3072
    assert len(query) == 3072
    assert client.embed_documents.call_args.args[0] == [
        "title: Kubernetes Pods | text: Pod details"
    ]
    assert client.embed_query.call_args.args[0] == "What is a Pod?"


@print_test_status
def test_embeddings_reject_a_wrong_dimension(test_settings):
    client = MagicMock(embed_query=MagicMock(return_value=[0.1, 0.2]))
    embeddings = GoogleEmbeddingService(settings=test_settings, client=client)

    with pytest.raises(EmbeddingError, match="Expected 3072-dimension"):
        embeddings.embed_query("What is a Pod?")


@print_test_status
def test_embeddings_configure_langchain_model_and_task_types(test_settings, monkeypatch):
    instances = []

    class FakeGoogleEmbeddings:
        def __init__(self, **kwargs):
            instances.append(kwargs)

        def embed_documents(self, texts):
            return [[0.1] * 3072 for _ in texts]

        def embed_query(self, text):
            return [0.2] * 3072

    module = ModuleType("langchain_google_genai")
    module.__dict__["GoogleGenerativeAIEmbeddings"] = FakeGoogleEmbeddings
    monkeypatch.setitem(sys.modules, "langchain_google_genai", module)

    embeddings = GoogleEmbeddingService(settings=test_settings)
    embeddings.embed_documents(["Pods"], titles=["Kubernetes Pods"])
    embeddings.embed_query("What is a Pod?")

    assert [instance["task_type"] for instance in instances] == [
        "RETRIEVAL_DOCUMENT",
        "QUESTION_ANSWERING",
    ]
    assert all(
        instance["model"] == "gemini-embedding-2-preview"
        and instance["output_dimensionality"] == 3072
        for instance in instances
    )


@print_test_status
def test_embeddings_reject_empty_query(test_settings):
    embeddings = GoogleEmbeddingService(settings=test_settings, client=object())

    with pytest.raises(EmbeddingError, match="empty query"):
        embeddings.embed_query("")
