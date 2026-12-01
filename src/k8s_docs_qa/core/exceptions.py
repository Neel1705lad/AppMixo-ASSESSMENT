"""Custom domain exceptions for the Kubernetes Documentation RAG application."""

from typing import Any, Optional


class K8sDocsQAException(Exception):
    """Base exception for all application errors."""

    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ScraperError(K8sDocsQAException):
    """Raised when URL scraping or page fetching fails."""
    pass


class IngestionError(K8sDocsQAException):
    """Raised when the end-to-end ingestion pipeline fails."""
    pass


class ParserError(K8sDocsQAException):
    """Raised when HTML parsing or content extraction fails."""
    pass


class ChunkingError(K8sDocsQAException):
    """Raised when document splitting or chunk creation fails."""
    pass


class EmbeddingError(K8sDocsQAException):
    """Raised when vector embedding generation fails."""
    pass


class StoreError(K8sDocsQAException):
    """Raised when vector database operations fail."""
    pass


class IndexEmptyError(StoreError):
    """Raised when the vector database collection contains no indexed documents."""
    pass


class RetrievalError(K8sDocsQAException):
    """Raised when document retrieval or similarity search fails."""
    pass


class LLMError(K8sDocsQAException):
    """Raised when Groq generation or structured response parsing fails."""
    pass
