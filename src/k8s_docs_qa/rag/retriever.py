"""Document retriever and similarity filtering for Kubernetes RAG pipeline."""

from dataclasses import dataclass
import logging
from typing import List, Optional

from langchain_core.documents import Document

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.vectorstore.pinecone_store import (
    PineconeVectorStore,
    get_vector_store,
)

logger = logging.getLogger(__name__)


@dataclass
class NumberedExcerpt:
    """A retrieved document excerpt assigned a 1-based index for grounded LLM citation."""
    index: int
    document: Document
    score: float


class DocumentRetriever:
    """Retrieves and relevance-filters documentation excerpts from Pinecone."""

    def __init__(
        self,
        vector_store: Optional[PineconeVectorStore] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store = vector_store or get_vector_store(self.settings)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[NumberedExcerpt]:
        """
        Retrieve and filter top_k document chunks with similarity score >= min_score.
        Returns 1-based numbered excerpts for grounded citation.
        """
        k = top_k if top_k is not None else self.settings.top_k
        threshold = min_score if min_score is not None else self.settings.min_score

        logger.info(f"Retrieving top {k} chunks for query (min_score={threshold})")
        scored_docs = self.vector_store.similarity_search_with_score(query=query, k=k)

        # Filter by threshold
        surviving: List[NumberedExcerpt] = []
        idx = 1
        for doc, score in scored_docs:
            if score >= threshold:
                surviving.append(NumberedExcerpt(index=idx, document=doc, score=score))
                idx += 1
            else:
                logger.debug(
                    f"Chunk {doc.metadata.get('chunk_id')} filtered out with score {score} < {threshold}"
                )

        logger.info(f"Retrieved {len(scored_docs)} candidates; {len(surviving)} passed threshold {threshold}")
        return surviving
