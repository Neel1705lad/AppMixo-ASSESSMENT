"""LangChain Google Gemini Embedding 2 client for document and query vectors."""

import logging
import math
import time
from typing import Any

from langchain_core.embeddings import Embeddings

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class GoogleEmbeddingService(Embeddings):
    """Generate validated retrieval embeddings using LangChain's Google integration."""

    def __init__(self, settings: Settings | None = None, client: Any = None) -> None:
        self.settings = settings or get_settings()
        self.model = self.settings.google_embedding_model
        self.dimension = self.settings.google_embedding_dimension
        self._api_key = (
            self.settings.google_api_key.get_secret_value()
            if self.settings.google_api_key
            else None
        )
        self._client = client
        self._clients: dict[str, Any] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self, task_type: str) -> Any:
        if self._client is not None:
            return self._client
        if task_type in self._clients:
            return self._clients[task_type]
        if not self._api_key:
            raise EmbeddingError("GOOGLE_API_KEY is missing")

        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            client = GoogleGenerativeAIEmbeddings(
                model=self.model,
                google_api_key=self._api_key,
                output_dimensionality=self.dimension,
                task_type=task_type,
            )
        except ImportError as exc:
            raise EmbeddingError(
                "The langchain-google-genai package is required for Gemini embeddings"
            ) from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to initialize Google Gemini embeddings: {type(exc).__name__}"
            ) from exc
        self._clients[task_type] = client
        return client

    @staticmethod
    def _document_input(text: str, title: str | None) -> str:
        clean_title = (title or "").strip() or "none"
        return f"title: {clean_title} | text: {text.strip()}"

    @staticmethod
    def _status_code(error: Exception) -> int | None:
        value = getattr(error, "code", None)
        if value is None:
            value = getattr(error, "status_code", None)
        if value is None:
            response = getattr(error, "response", None)
            value = getattr(response, "status_code", None)
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _embed_formatted_text(self, text: str, task_type: str) -> list[float]:
        if not text.strip():
            raise EmbeddingError("Cannot embed empty text.")

        client = self._get_client(task_type)
        retryable_statuses = {408, 429, 500, 502, 503, 504}
        retries = max(1, self.settings.google_embedding_max_retries)

        for attempt in range(1, retries + 1):
            try:
                if task_type == "RETRIEVAL_DOCUMENT":
                    values = client.embed_documents([text])[0]
                else:
                    values = client.embed_query(text)
                vector = [float(value) for value in values]
                if len(vector) != self.dimension:
                    raise EmbeddingError(
                        f"Expected {self.dimension}-dimension embedding, received {len(vector)}"
                    )
                if not all(math.isfinite(value) for value in vector):
                    raise EmbeddingError("Google returned non-finite embedding values")
                return vector
            except EmbeddingError:
                raise
            except Exception as exc:
                status_code = self._status_code(exc)
                is_timeout = "timeout" in type(exc).__name__.lower()
                if attempt < retries and (status_code in retryable_statuses or is_timeout):
                    delay = min(2 ** (attempt - 1), 8)
                    logger.warning(
                        "Gemini embedding request failed (%s); retrying in %s seconds",
                        type(exc).__name__,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                logger.error("Gemini embedding request failed (%s)", type(exc).__name__)
                raise EmbeddingError(
                    f"Google Gemini embedding request failed ({type(exc).__name__})"
                ) from exc

        raise EmbeddingError("Google Gemini embedding request exhausted its retries")

    def embed_documents(
        self,
        texts: list[str],
        titles: list[str] | None = None,
    ) -> list[list[float]]:
        """Embed each document separately using its title as additional context."""
        if not texts:
            return []
        if titles is not None and len(titles) != len(texts):
            raise EmbeddingError("The number of document titles must match the text count")

        return [
            self._embed_formatted_text(
                self._document_input(text, titles[index] if titles else None),
                "RETRIEVAL_DOCUMENT",
            )
            for index, text in enumerate(texts)
        ]

    def embed_query(self, text: str) -> list[float]:
        """Embed a retrieval query using the matching question-answering instruction."""
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return self._embed_formatted_text(
            text.strip(),
            self.settings.google_embedding_query_task.upper(),
        )

    def verify_model(self) -> int:
        """Call the configured model once and return its verified output dimension."""
        return len(self.embed_query("Kubernetes documentation indexing check"))

    def close(self) -> None:
        clients = {id(client): client for client in self._clients.values()}
        if self._client is not None:
            clients[id(self._client)] = self._client
        for client in clients.values():
            if hasattr(client, "close"):
                client.close()


_embedding_service_instance: GoogleEmbeddingService | None = None


def get_embedding_service(settings: Settings | None = None) -> GoogleEmbeddingService:
    """Return the process-wide Google embedding service."""
    global _embedding_service_instance
    if _embedding_service_instance is None:
        _embedding_service_instance = GoogleEmbeddingService(settings=settings)
    return _embedding_service_instance
