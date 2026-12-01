"""FastAPI application entry point for the Kubernetes Documentation RAG service."""

import logging
import uuid

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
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
setup_logging(log_level=settings.log_level)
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


# Exception Handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    req_id = _get_request_id(request)
    details = jsonable_encoder(exc.errors(), custom_encoder={ValueError: str})
    # Format a readable error summary
    error_msgs = [f"{err['loc'][-1]}: {err['msg']}" for err in details if 'loc' in err and 'msg' in err]
    summary = "; ".join(error_msgs) if error_msgs else "Invalid request parameters."

    error_resp = ErrorResponse(
        error=ErrorDetail(
            code="invalid_request",
            message=summary,
            request_id=req_id,
            details=details,
        )
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=error_resp.model_dump(),
    )


@app.exception_handler(IndexEmptyError)
async def index_empty_handler(request: Request, exc: IndexEmptyError) -> JSONResponse:
    req_id = _get_request_id(request)
    error_resp = ErrorResponse(
        error=ErrorDetail(
            code="index_empty",
            message=exc.message or "Vector store index is empty. Please run indexing.",
            request_id=req_id,
            details=exc.details,
        )
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=error_resp.model_dump(),
    )


@app.exception_handler(StoreError)
async def store_error_handler(request: Request, exc: StoreError) -> JSONResponse:
    req_id = _get_request_id(request)
    error_resp = ErrorResponse(
        error=ErrorDetail(
            code="vector_store_unavailable",
            message="The vector database service is temporarily unavailable.",
            request_id=req_id,
            details=str(exc) if settings.debug else None,
        )
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=error_resp.model_dump(),
    )


@app.exception_handler(LLMError)
async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    req_id = _get_request_id(request)
    error_resp = ErrorResponse(
        error=ErrorDetail(
            code="llm_unavailable",
            message="The language model service is temporarily unavailable.",
            request_id=req_id,
            details=str(exc) if settings.debug else None,
        )
    )
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content=error_resp.model_dump(),
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = _get_request_id(request)
    logger.error(f"Unhandled internal server error [request_id={req_id}]: {exc}", exc_info=True)
    error_resp = ErrorResponse(
        error=ErrorDetail(
            code="internal_error",
            message="An unexpected internal server error occurred.",
            request_id=req_id,
            details=None,  # Never expose stack traces
        )
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_resp.model_dump(),
    )


# Register routers
app.include_router(ask_router)
app.include_router(health_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
