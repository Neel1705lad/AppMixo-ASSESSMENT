"""API and LLM response models."""

from typing import List, Optional
from pydantic import BaseModel, Field


class LLMAnswer(BaseModel):
    """Structured output expected directly from Groq LLM."""
    answerable: bool = Field(
        ...,
        description="Whether the provided documentation excerpts contained sufficient facts to answer the question"
    )
    answer: str = Field(
        ...,
        description="The grounded answer derived exclusively from the provided excerpts, or refusal explanation"
    )
    used: List[int] = Field(
        default_factory=list,
        description="List of 1-based indices of the retrieved excerpts that directly supported the answer"
    )


class SourceReference(BaseModel):
    """Verified source citation derived strictly from retrieved chunk metadata."""
    url: str = Field(..., description="Canonical URL of the documentation page")
    title: str = Field(..., description="Title of the documentation page")
    section: str = Field(..., description="Section hierarchy path within the page")
    anchor_url: str = Field(..., description="Direct deep-link URL with anchor fragment")
    score: float = Field(..., description="Cosine similarity score (0.0 to 1.0)")


class AskResponse(BaseModel):
    """Unified API response for /ask endpoint."""
    question: str
    refused: bool
    answer: Optional[str] = None
    refusal_reason: Optional[str] = None
    sources: List[SourceReference] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Liveness probe response."""
    status: str = "ok"
    version: str = "0.1.0"


class ReadyResponse(BaseModel):
    """Readiness probe response confirming vector store health."""
    status: str
    collection_name: str = Field(..., description="Configured Pinecone index name")
    total_documents: int
    indexed_urls: int
