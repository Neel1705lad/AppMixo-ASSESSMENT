"""API and LLM response models."""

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
    used: list[int] = Field(
        default_factory=list,
        description="List of 1-based indices of the retrieved excerpts that directly supported the answer"
    )


class SourceResponse(BaseModel):
    """Verified source citation derived strictly from retrieved chunk metadata."""
    url: str = Field(..., description="URL of the source documentation page")
    title: str = Field(..., description="Title stored with the retrieved documentation chunk")
    section: str = Field(..., description="Section stored with the retrieved documentation chunk")
    anchor_url: str = Field(..., description="Source section URL stored with the retrieved chunk")
    score: float = Field(
        ...,
        description=(
            "Raw Pinecone cosine-similarity score; this is not an answer-confidence probability."
        ),
    )


class AskResponse(BaseModel):
    """Unified API response for /ask endpoint."""
    question: str
    refused: bool
    answer: str | None = None
    refusal_reason: str | None = None
    sources: list[SourceResponse] = Field(default_factory=list)


SourceReference = SourceResponse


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
