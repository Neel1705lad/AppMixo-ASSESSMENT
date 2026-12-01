"""Standardized API error contract models."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Detailed error object conforming to the assessment contract."""
    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable explanation of the error")
    request_id: str = Field(..., description="Unique request identifier for tracing")
    details: Optional[Any] = Field(default=None, description="Optional diagnostic details or validation errors")


class ErrorResponse(BaseModel):
    """Top-level error response envelope."""
    error: ErrorDetail
