"""RAG orchestration service coordinating retrieval, generation, citation verification, and refusal."""

import logging
from typing import Dict, List, Optional, Set, Tuple

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.core.exceptions import IndexEmptyError
from k8s_docs_qa.models.response_model import AskResponse, SourceResponse
from k8s_docs_qa.rag.generator import GroqGenerator
from k8s_docs_qa.rag.retriever import DocumentRetriever, NumberedExcerpt
from k8s_docs_qa.utils.url_utils import normalize_url

logger = logging.getLogger(__name__)


class RAGService:
    """Orchestrates document retrieval, grounded answer generation, and strict citation validation."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        retriever: Optional[DocumentRetriever] = None,
        generator: Optional[GroqGenerator] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or DocumentRetriever(settings=self.settings)
        self.generator = generator or GroqGenerator(settings=self.settings)

    def answer_question(
        self,
        question: str,
        top_k: Optional[int] = None,
    ) -> AskResponse:
        """
        Execute RAG workflow:
        1. Check index population.
        2. Retrieve and threshold-filter relevant chunks.
        3. Immediate refusal if no chunks qualify.
        4. LLM synthesis with numbered excerpt context.
        5. Grounded validation of cited excerpt IDs.
        6. Build citations strictly from retrieval metadata.
        """
        # Step 1: Check if vector store has any indexed documents
        total_indexed = self.retriever.vector_store.count()
        if total_indexed == 0:
            logger.error("Vector store collection is empty.")
            raise IndexEmptyError("The vector database collection contains no indexed documents. Run indexing first.")

        # Step 2: Retrieve relevant excerpts
        excerpts = self.retriever.retrieve(query=question, top_k=top_k)

        # Step 3: Immediate refusal if no relevant chunks pass min_score
        if not excerpts:
            logger.info(f"No chunks met min_score threshold for question: '{question}'")
            return AskResponse(
                question=question,
                refused=True,
                answer=None,
                refusal_reason="no_relevant_content",
                sources=[],
            )

        # Step 4: Call Groq generator
        llm_answer = self.generator.generate_answer(question=question, excerpts=excerpts)

        # Step 5: Check if LLM determined question is unanswerable from documentation
        if not llm_answer.answerable or not llm_answer.answer.strip():
            logger.info(f"LLM marked question as unanswerable: '{question}'")
            return AskResponse(
                question=question,
                refused=True,
                answer=None,
                refusal_reason="no_relevant_content",
                sources=[],
            )

        # Step 6: Validate used excerpt indices
        valid_indices: Dict[int, NumberedExcerpt] = {exc.index: exc for exc in excerpts}
        cited_indices = list(dict.fromkeys(llm_answer.used))

        invalid_ids = [idx for idx in cited_indices if idx not in valid_indices]
        if invalid_ids or not cited_indices:
            logger.warning("Invalid supporting evidence cited by LLM: %s", cited_indices)
            return AskResponse(
                question=question,
                refused=True,
                answer=None,
                refusal_reason="invalid_supporting_evidence",
                sources=[],
            )

        # Step 7: Build verified sources strictly from retrieved metadata
        sources: List[SourceResponse] = []
        seen_sources: Set[Tuple[str, str]] = set()

        for idx in cited_indices:
            exc = valid_indices[idx]
            meta = exc.document.metadata
            url = str(meta.get("url") or "").strip()
            title = str(meta.get("title") or "").strip()
            section = str(meta.get("section") or "").strip()
            anchor_url = str(meta.get("anchor_url") or "").strip()
            normalized_url = normalize_url(url)

            if not normalized_url or not title or not section or not anchor_url:
                logger.warning(
                    "Retrieved excerpt %s is missing source metadata",
                    meta.get("chunk_id", idx),
                )
                return AskResponse(
                    question=question,
                    refused=True,
                    answer=None,
                    refusal_reason="invalid_supporting_evidence",
                    sources=[],
                )

            source_key = (normalized_url, section)
            if source_key in seen_sources:
                continue
            seen_sources.add(source_key)

            sources.append(
                SourceResponse(
                    url=url,
                    title=title,
                    section=section,
                    anchor_url=anchor_url,
                    score=exc.score,
                )
            )

        return AskResponse(
            question=question,
            refused=False,
            answer=llm_answer.answer.strip(),
            refusal_reason=None,
            sources=sources,
        )
