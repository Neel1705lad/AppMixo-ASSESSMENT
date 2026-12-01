"""End-to-end ingestion pipeline service connecting scraping, parsing, chunking, and indexing."""

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.core.exceptions import IngestionError, ScraperError
from k8s_docs_qa.ingestion.chunker import StructureAwareChunker
from k8s_docs_qa.ingestion.parser import K8sDocParser
from k8s_docs_qa.ingestion.scraper import PageMetadata, ScrapeReport, Scraper
from k8s_docs_qa.models.document_model import StructuredDocument
from k8s_docs_qa.utils.fingerprint_utils import calculate_page_fingerprint
from k8s_docs_qa.utils.url_utils import get_url_sha1
from k8s_docs_qa.vectorstore.pinecone_store import (
    PineconeVectorStore,
    get_vector_store,
)

logger = logging.getLogger(__name__)


@dataclass
class IndexingReport:
    total_scraped_pages: int = 0
    successful_pages: int = 0
    skipped_unchanged_pages: int = 0
    indexed_pages: int = 0
    failed_pages: int = 0
    total_sections: int = 0
    total_chunks: int = 0
    details: List[Dict[str, str]] = field(default_factory=list)


class IngestionService:
    """Coordinates scraping, parsing, chunking, and incremental vector storage."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        scraper: Optional[Scraper] = None,
        parser: Optional[K8sDocParser] = None,
        chunker: Optional[StructureAwareChunker] = None,
        vector_store: Optional[PineconeVectorStore] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.scraper = scraper or Scraper(self.settings)
        self.parser = parser or K8sDocParser(self.settings)
        self.chunker = chunker or StructureAwareChunker(self.settings)
        self.vector_store = vector_store or get_vector_store(self.settings)

    def run_pipeline(
        self,
        urls: Optional[List[str]] = None,
        refresh_scrape: bool = False,
        force_reindex: bool = False,
    ) -> Tuple[ScrapeReport, IndexingReport]:
        """Execute the complete ingestion workflow from raw URLs to the vector store."""
        logger.info("Starting documentation ingestion pipeline...")

        # Step 1: Scrape URLs
        scraped_pages, scrape_report = self.scraper.scrape_all(
            urls=urls, refresh=refresh_scrape
        )

        indexing_report = IndexingReport(
            total_scraped_pages=len(scraped_pages),
        )

        # Step 2: Parse and index pages
        for page_meta in scraped_pages:
            if page_meta.status_code != 200 or not page_meta.content_path:
                indexing_report.failed_pages += 1
                continue

            try:
                html_path = Path(page_meta.content_path)
                if not html_path.exists():
                    indexing_report.failed_pages += 1
                    continue

                html_content = html_path.read_text(encoding="utf-8")
                struct_doc = self.parser.parse_html(
                    html_content=html_content,
                    url=page_meta.url,
                    normalized_url=page_meta.normalized_url,
                )

                indexing_report.successful_pages += 1
                indexing_report.total_sections += len(struct_doc.sections)

                # Step 3: Fingerprinting and incremental check
                fingerprint = calculate_page_fingerprint(
                    parsed_content=struct_doc.model_dump(),
                    parser_version=struct_doc.parser_version,
                    chunker_version=self.chunker.CHUNKER_VERSION,
                    embedding_model=self.settings.google_embedding_model,
                )

                stored_fingerprint = self.vector_store.get_page_fingerprint(struct_doc.page_id)
                if not force_reindex and stored_fingerprint == fingerprint:
                    logger.info(f"Page unchanged, skipping re-indexing: {struct_doc.normalized_url}")
                    indexing_report.skipped_unchanged_pages += 1
                    continue

                # Step 4: Generate structure-aware chunks
                chunks = self.chunker.chunk_document(struct_doc)
                indexing_report.total_chunks += len(chunks)

                # Step 5: Upsert replacement chunks first, then prune obsolete
                self.vector_store.upsert_page_chunks(
                    page_id=struct_doc.page_id,
                    normalized_url=struct_doc.normalized_url,
                    chunks=chunks,
                    fingerprint=fingerprint,
                )

                indexing_report.indexed_pages += 1
                logger.info(
                    f"Successfully indexed {len(chunks)} chunks for {struct_doc.normalized_url}"
                )

            except Exception as e:
                logger.error(f"Error indexing page {page_meta.normalized_url}: {e}")
                indexing_report.failed_pages += 1
                indexing_report.details.append({
                    "url": page_meta.normalized_url,
                    "error": str(e),
                })

        return scrape_report, indexing_report
