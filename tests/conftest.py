"""Pytest configuration, shared test fixtures, and mock implementations."""

import hashlib
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from typing import Any, Generator, List
import pytest
from langchain_core.embeddings import Embeddings

from k8s_docs_qa.core.config import Settings
from k8s_docs_qa.models.response_model import LLMAnswer
from k8s_docs_qa.vectorstore.pinecone_store import PineconeVectorStore


class FakeDeterministicEmbeddings(Embeddings):
    """Generates deterministic 3072-dimensional mock embeddings for offline testing."""

    def _embed_str(self, text: str) -> List[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        # Repeat to produce the configured Gemini Embedding 2 dimensions.
        raw_vals = [float(b) / 255.0 for b in h]
        extended = (raw_vals * 96)[:3072]
        # Normalize to unit length
        norm = sum(x * x for x in extended) ** 0.5 or 1.0
        return [x / norm for x in extended]

    def embed_documents(
        self,
        texts: List[str],
        titles: List[str] | None = None,
    ) -> List[List[float]]:
        return [self._embed_str(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_str(text)


class FakePineconeDocuments:
    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def batch_upsert(self, namespace: str, documents: list[dict[str, Any]], **kwargs: Any):
        for document in documents:
            self.records[document["_id"]] = dict(document, namespace=namespace)
        return SimpleNamespace(errors=[], failed_items=[])

    def delete(self, namespace: str, ids: list[str]):
        for document_id in ids:
            record = self.records.get(document_id)
            if record and record["namespace"] == namespace:
                del self.records[document_id]

    def fetch(self, namespace: str, ids: list[str], include_fields: list[str]):
        return SimpleNamespace(
            documents={
                document_id: SimpleNamespace(id=document_id)
                for document_id in ids
                if document_id in self.records
                and self.records[document_id]["namespace"] == namespace
            }
        )

    def search(
        self,
        namespace: str,
        top_k: int,
        score_by: list[dict[str, Any]],
        include_fields: list[str],
        filter: dict[str, Any] | None = None,
    ):
        query = score_by[0]["values"]
        matches = []
        for record in self.records.values():
            if record["namespace"] != namespace:
                continue
            if filter and any(record.get(key) != value for key, value in filter.items()):
                continue
            values = record["embedding"]
            score = sum(left * right for left, right in zip(query, values))
            fields = {
                key: value
                for key, value in record.items()
                if key in include_fields
            }
            matches.append(
                SimpleNamespace(_id=record["_id"], _score=score, fields=fields)
            )
        matches.sort(key=lambda match: match._score, reverse=True)
        return SimpleNamespace(result=SimpleNamespace(hits=matches[:top_k]))


class FakePineconeIndex:
    def __init__(self, documents: FakePineconeDocuments) -> None:
        self.documents = documents

    def describe_index_stats(self):
        namespaces: dict[str, int] = {}
        for record in self.documents.records.values():
            namespaces[record["namespace"]] = namespaces.get(record["namespace"], 0) + 1
        return SimpleNamespace(
            namespaces={
                namespace: SimpleNamespace(vector_count=count)
                for namespace, count in namespaces.items()
            },
            total_vector_count=len(self.documents.records),
        )


class FakePineconeIndexes:
    def __init__(self) -> None:
        self.description = None

    def list(self):
        if self.description is None:
            return []
        return [SimpleNamespace(name=self.description.name)]

    def create(self, name: str, schema: dict[str, Any], **kwargs: Any):
        dense_field = schema["fields"]["embedding"]
        self.description = SimpleNamespace(
            name=name,
            schema=SimpleNamespace(
                fields={
                    "embedding": SimpleNamespace(
                        dimension=dense_field["dimension"],
                        metric=dense_field["metric"],
                    )
                }
            ),
            status=SimpleNamespace(ready=True),
        )

    def describe(self, name: str):
        return self.description


class FakePineconeClient:
    def __init__(self) -> None:
        self.indexes = FakePineconeIndexes()
        self.documents = FakePineconeDocuments()
        self._index = FakePineconeIndex(self.documents)

    def index(self, name: str):
        return self._index


class FakeStructuredGroqLLM:
    """Mock Groq LLM returning predefined or structured LLMAnswer responses."""

    def __init__(self, canned_answer: LLMAnswer = None) -> None:
        self.canned_answer = canned_answer or LLMAnswer(
            answerable=True,
            answer="A Pod is the smallest deployable computing unit in Kubernetes.",
            used=[1],
        )

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        return self.canned_answer


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Provide a temporary directory cleaned up after test completion."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def test_settings(temp_dir: Path) -> Settings:
    """Provide isolated Settings pointing to temporary directories."""
    return Settings(
        APP_NAME="K8s RAG Test",
        APP_ENV="test",
        DEBUG=True,
        GOOGLE_EMBEDDING_DIMENSION=3072,
        GOOGLE_API_KEY="test-google-key",
        PINECONE_API_KEY="test-pinecone-key",
        PINECONE_MANIFEST_PATH=temp_dir / "pinecone_manifest.json",
        CHUNK_SIZE=1400,
        TOP_K=5,
        MIN_SCORE=0.70,
        raw_data_dir=temp_dir / "raw",
        parsed_data_dir=temp_dir / "parsed",
        urls_file=temp_dir / "urls.txt",
    )


@pytest.fixture
def fake_embeddings() -> FakeDeterministicEmbeddings:
    return FakeDeterministicEmbeddings()


@pytest.fixture
def fake_vector_store(
    test_settings: Settings,
    fake_embeddings: FakeDeterministicEmbeddings,
) -> PineconeVectorStore:
    return PineconeVectorStore(
        settings=test_settings,
        embedding_service=fake_embeddings,
        client=FakePineconeClient(),
        region_validator=lambda cloud, region: None,
    )


@pytest.fixture
def sample_k8s_html() -> str:
    fixture_path = Path(__file__).parent / "fixtures" / "sample_kubernetes.html"
    return fixture_path.read_text(encoding="utf-8")


@pytest.fixture
def sample_code_html() -> str:
    fixture_path = Path(__file__).parent / "fixtures" / "sample_code.html"
    return fixture_path.read_text(encoding="utf-8")


@pytest.fixture
def sample_table_html() -> str:
    fixture_path = Path(__file__).parent / "fixtures" / "sample_table.html"
    return fixture_path.read_text(encoding="utf-8")
