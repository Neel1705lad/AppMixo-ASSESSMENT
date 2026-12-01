"""Standardized API error contract models."""

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Detailed error object conforming to the assessment contract."""
    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable explanation of the error")
    request_id: str = Field(..., description="Unique request identifier for tracing")
    details: str | None = Field(
        default=None,
        description="Safe, non-sensitive details for the client; null for unexpected failures.",
    )


class ErrorResponse(BaseModel):
    """Top-level error response envelope."""
    error: ErrorDetail
