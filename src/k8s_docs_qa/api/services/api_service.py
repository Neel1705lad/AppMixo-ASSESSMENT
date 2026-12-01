"""Service layer bridging API endpoints with asynchronous execution of the RAG pipeline."""

import asyncio
import logging
from typing import Optional

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.models.request_model import AskRequest
from k8s_docs_qa.models.response_model import AskResponse, HealthResponse, ReadyResponse
from k8s_docs_qa.rag.rag_service import RAGService
from k8s_docs_qa.vectorstore.pinecone_store import PineconeVectorStore

logger = logging.getLogger(__name__)


class APIService:
    """Provides high-level asynchronous operations for API controllers."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        rag_service: Optional[RAGService] = None,
        vector_store: Optional[PineconeVectorStore] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.rag_service = rag_service or RAGService(settings=self.settings)
        self.vector_store = vector_store or self.rag_service.retriever.vector_store

    async def ask(self, payload: AskRequest) -> AskResponse:
        """Run question answering asynchronously without blocking the event loop."""
        response = await asyncio.to_thread(
            self.rag_service.answer_question,
            question=payload.question.strip(),
            top_k=payload.top_k,
        )
        response.question = payload.question
        return response

    def check_liveness(self) -> HealthResponse:
        """Simple liveness check confirming the application process is running."""
        return HealthResponse(status="ok", version="0.1.0")

    async def check_readiness(self) -> ReadyResponse:
        """Verify vector database connectivity and collection state."""
        def _inspect_store():
            stats = self.vector_store.get_index_stats()
            urls = self.vector_store.list_indexed_urls()
            return stats, len(urls)

        stats, url_count = await asyncio.to_thread(_inspect_store)
        count = stats["vector_count"]

        if count == 0:
            status = "unpopulated"
        else:
            status = "ready"

        return ReadyResponse(
            status=status,
            collection_name=stats["index_name"],
            total_documents=count,
            indexed_urls=url_count,
        )
