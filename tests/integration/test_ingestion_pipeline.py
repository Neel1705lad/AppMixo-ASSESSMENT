"""Integration tests for parsing, chunking, and Pinecone-backed indexing."""

import json
from pathlib import Path
import pytest

from k8s_docs_qa.ingestion.chunker import StructureAwareChunker
from k8s_docs_qa.ingestion.ingestion_service import IngestionService
from k8s_docs_qa.ingestion.parser import K8sDocParser
from k8s_docs_qa.ingestion.scraper import PageMetadata, Scraper
def test_full_ingestion_and_idempotent_indexing(
    test_settings,
    fake_vector_store,
    sample_k8s_html,
):
    # Setup scraper with cached HTML
    scraper = Scraper(test_settings)
    url = "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"
    sha1 = "a1b2c3d4e5f6071829384756"
    html_file = test_settings.raw_data_dir / f"{sha1}.html"
    html_file.write_text(sample_k8s_html, encoding="utf-8")

    meta = PageMetadata(
        url=url,
        normalized_url=url,
        sha1=sha1,
        status_code=200,
        content_path=str(html_file),
    )
    scraper.save_cache(meta)

    service = IngestionService(
        settings=test_settings,
        scraper=scraper,
        parser=K8sDocParser(test_settings),
        chunker=StructureAwareChunker(test_settings),
        vector_store=fake_vector_store,
    )

    # First run: should index all chunks
    _, report1 = service.run_pipeline(urls=[url])
    assert report1.indexed_pages == 1
    assert report1.skipped_unchanged_pages == 0
    total_docs_run1 = fake_vector_store.count()
    assert total_docs_run1 > 0

    # Second run: content is unchanged, should skip indexing
    _, report2 = service.run_pipeline(urls=[url])
    assert report2.indexed_pages == 0
    assert report2.skipped_unchanged_pages == 1
    assert fake_vector_store.count() == total_docs_run1  # No duplicate chunks!
