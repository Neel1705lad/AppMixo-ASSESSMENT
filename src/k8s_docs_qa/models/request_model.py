"""API request data models and validation."""

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    """Request payload for /ask endpoint."""
    question: str = Field(
        ...,
        description="The question to ask about Kubernetes documentation",
        examples=["What is a Kubernetes Pod?"]
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        strict=True,
        description="Number of document excerpts to retrieve (1 to 10)",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 3:
            raise ValueError("Question must be at least 3 characters long after stripping whitespace.")
        if len(stripped) > 1000:
            raise ValueError("Question must not exceed 1000 characters.")
        return value
