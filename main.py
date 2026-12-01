"""FastAPI application entry point for the Kubernetes Documentation RAG service."""

import logging
import time
import uuid

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from k8s_docs_qa.api.middleware.request_id import RequestIdMiddleware
from k8s_docs_qa.api.routes.ask import router as ask_router
from k8s_docs_qa.api.routes.health import router as health_router
from k8s_docs_qa.core.config import get_settings
from k8s_docs_qa.core.exceptions import (
    IndexEmptyError,
    LLMError,
    StoreError,
)
from k8s_docs_qa.core.lifespan import lifespan
from k8s_docs_qa.core.logging_config import setup_logging
from k8s_docs_qa.models.error_model import ErrorDetail, ErrorResponse

# Initialize logging
settings = get_settings()
setup_logging(log_level=settings.log_level, structured=True)
logger = logging.getLogger("main")

# Build FastAPI app
app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Kubernetes Documentation RAG API powered by FastAPI, Gemini Embedding 2, Pinecone, and Groq.",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Attach request tracking middleware
app.add_middleware(RequestIdMiddleware)


def _get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


def _error_headers(request: Request, request_id: str) -> dict[str, str]:
    headers = {"X-Request-ID": request_id}
    started_at = getattr(request.state, "request_started_at", None)
    if started_at is not None:
        headers["X-Process-Time-Ms"] = str(round((time.perf_counter() - started_at) * 1000, 2))
    return headers


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: str | None = None,
) -> JSONResponse:
    request_id = _get_request_id(request)
    error_resp = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=request_id,
            details=details,
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=error_resp.model_dump(mode="json"),
        headers=_error_headers(request, request_id),
    )


def _log_handled_exception(request: Request, exc: Exception, message: str) -> None:
    logger.error(
        message,
        exc_info=(type(exc), exc, exc.__traceback__),
        extra={
            "request_id": _get_request_id(request),
            "error_type": type(exc).__name__,
        },
    )


# Exception Handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    messages = []
    for error in exc.errors():
        location = error.get("loc", ())
        field_name = str(location[-1]) if location else "request"
        messages.append(f"{field_name}: {error.get('msg', 'invalid value')}")
    details = "; ".join(messages) or "The request body is invalid."
    return _error_response(
        request,
        status_code=422,
        code="INVALID_INPUT",
        message="Invalid question or top_k parameter.",
        details=details,
    )


@app.exception_handler(IndexEmptyError)
async def index_empty_handler(request: Request, exc: IndexEmptyError) -> JSONResponse:
    logger.warning(
        "Pinecone index contains no indexed documents",
        extra={"request_id": _get_request_id(request), "error_type": type(exc).__name__},
    )
    return _error_response(
        request,
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        code="VECTOR_DATABASE_UNAVAILABLE",
        message="Pinecone is unavailable or the index is not initialized.",
        details="The configured Pinecone namespace has no indexed vectors. Run indexing first.",
    )


@app.exception_handler(StoreError)
async def store_error_handler(request: Request, exc: StoreError) -> JSONResponse:
    _log_handled_exception(request, exc, "Pinecone request failed")
    return _error_response(
        request,
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        code="VECTOR_DATABASE_UNAVAILABLE",
        message="Pinecone is unavailable or the index is not initialized.",
    )


@app.exception_handler(LLMError)
async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    _log_handled_exception(request, exc, "Groq generation failed")
    return _error_response(
        request,
        status_code=status.HTTP_502_BAD_GATEWAY,
        code="LLM_GENERATION_FAILED",
        message="Unable to generate an answer from the language model.",
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    _log_handled_exception(request, exc, "Unhandled request failure")
    return _error_response(
        request,
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected internal error occurred.",
    )


# Register routers
app.include_router(ask_router)
app.include_router(health_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
