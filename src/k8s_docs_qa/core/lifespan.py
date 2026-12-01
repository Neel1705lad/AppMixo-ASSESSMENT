"""Application lifespan context manager for initializing and tearing down shared services."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import FastAPI

from k8s_docs_qa.core.config import get_settings
from k8s_docs_qa.vectorstore.pinecone_store import get_vector_store

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Manage lifecycle of persistent services:
    - Initializes the Pinecone vector store.
    - Pre-initializes the Google Gemini embedding client.
    - Closes resources cleanly on shutdown.
    """
    settings = get_settings()
    logger.info(f"Starting {settings.app_name} (env={settings.app_env})...")

    try:
        # Pre-initialize embedding service singleton
        vector_store = get_vector_store(settings)
        embedding_service = vector_store.embedding_service
        app.state.embedding_service = embedding_service
        logger.info(f"Pre-initialized embedding service with {settings.google_embedding_model}")

        app.state.vector_store = vector_store
        doc_count = vector_store.count()
        logger.info(
            "Connected to Pinecone index '%s' (%s chunks)",
            settings.pinecone_index_name,
            doc_count,
        )

    except Exception as e:
        logger.warning(
            f"Non-fatal warning during startup initialization: {e}. "
            "Server will still start; readiness probe will report degraded state."
        )

    yield

    logger.info("Shutting down application and freeing resources...")
    embedding_service = getattr(app.state, "embedding_service", None)
    if embedding_service is not None:
        embedding_service.close()
    vector_store = getattr(app.state, "vector_store", None)
    if vector_store is not None:
        vector_store.close()
