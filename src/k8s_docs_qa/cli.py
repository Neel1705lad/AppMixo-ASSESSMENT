"""Command line interface commands for scraping, indexing, page inspection, and statistics."""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys

from k8s_docs_qa.core.config import get_settings
from k8s_docs_qa.core.logging_config import setup_logging
from k8s_docs_qa.ingestion.ingestion_service import IngestionService
from k8s_docs_qa.ingestion.scraper import Scraper
from k8s_docs_qa.utils.url_utils import get_url_sha1, normalize_url
from k8s_docs_qa.vectorstore.pinecone_store import PineconeVectorStore

logger = logging.getLogger(__name__)


def run_scrape(refresh: bool = False) -> None:
    """Execute scraping of URLs defined in urls.txt."""
    settings = get_settings()
    setup_logging(log_level=settings.log_level)
    print("\n" + "=" * 60)
    print("  KUBERNETES DOCUMENTATION SCRAPER")
    print("=" * 60)
    print(f"URLs source:    {settings.urls_file}")
    print(f"Refresh mode:   {refresh}")
    print(f"Raw cache dir:  {settings.raw_data_dir}")
    print("-" * 60)

    scraper = Scraper(settings)
    results, report = scraper.scrape_all(refresh=refresh)

    print("\n--- SCRAPING REPORT ---")
    print(f"Total input URLs:        {report.total_input_urls}")
    print(f"Unique URLs:             {report.unique_urls}")
    print(f"Skipped duplicates:      {len(report.skipped_duplicates)}")
    for dup in report.skipped_duplicates:
        print(f"  - [DUPLICATE] {dup}")
    print(f"Robots.txt checks made:  {report.robots_checks}")
    print(f"Page requests sent:      {report.pages_requested}")
    print(f"Cache hits (200 OK):     {report.cache_hits}")
    print(f"Cached 404 hits:         {report.cached_404_hits}")
    print(f"Successful downloads:    {report.successful_downloads}")
    print(f"404 Not Found URLs:      {len(report.not_found_urls)}")
    for nf in report.not_found_urls:
        print(f"  - [NOT FOUND] {nf}")
    if report.failed_urls:
        print(f"Failed requests:         {len(report.failed_urls)}")
        for f in report.failed_urls:
            print(f"  - [ERROR] {f['url']}: {f['reason']}")
    print("=" * 60 + "\n")


def run_index(force: bool = False) -> None:
    """Execute parsing, chunking, and incremental vector indexing into Pinecone."""
    settings = get_settings()
    setup_logging(log_level=settings.log_level)
    print("\n" + "=" * 60)
    print("  KUBERNETES DOCUMENTATION INDEXER")
    print("=" * 60)
    print(f"Force re-index:   {force}")
    print(f"Embedding model:  {settings.google_embedding_model}")
    print(f"Pinecone index:   {settings.pinecone_index_name}")
    print(f"Pinecone namespace: {settings.pinecone_namespace}")
    print("-" * 60)

    service = IngestionService(settings)
    _, index_report = service.run_pipeline(force_reindex=force)

    print("\n--- INDEXING REPORT ---")
    print(f"Total scraped pages:     {index_report.total_scraped_pages}")
    print(f"Successful pages:        {index_report.successful_pages}")
    print(f"Skipped unchanged pages: {index_report.skipped_unchanged_pages}")
    print(f"Newly indexed pages:     {index_report.indexed_pages}")
    print(f"Failed pages:            {index_report.failed_pages}")
    print(f"Total parsed sections:   {index_report.total_sections}")
    print(f"Total chunks generated:  {index_report.total_chunks}")
    print(f"Current index docs:      {service.vector_store.count()}")
    print("=" * 60 + "\n")


def run_inspect(url_or_sha1: str) -> None:
    """Inspect structured parsed data and chunks for a given URL or SHA-1 hash."""
    settings = get_settings()
    sha1 = url_or_sha1 if len(url_or_sha1) == 40 else get_url_sha1(normalize_url(url_or_sha1))
    parsed_path = Path(settings.parsed_data_dir) / f"{sha1}.json"

    if not parsed_path.exists():
        print(f"No parsed data found for '{url_or_sha1}' (checked {parsed_path})")
        sys.exit(1)

    data = json.loads(parsed_path.read_text(encoding="utf-8"))
    print("\n" + "=" * 60)
    print("  PAGE EXTRACTION INSPECTION")
    print("=" * 60)
    print(f"Title:           {data.get('title')}")
    print(f"Normalized URL:  {data.get('normalized_url')}")
    print(f"Page ID:         {data.get('page_id')}")
    print(f"Parser version:  {data.get('parser_version')}")
    print(f"Sections count:  {len(data.get('sections', []))}")
    print("-" * 60)

    for i, sec in enumerate(data.get("sections", []), 1):
        print(f"\n[Section {i}] {sec.get('section_path')} (heading_id: {sec.get('heading_id')})")
        elements = sec.get("elements", [])
        print(f"  Elements: {len(elements)}")
        for elem in elements:
            etype = elem.get("element_type")
            if etype == "code_block":
                lang = elem.get("language") or "text"
                code_preview = elem.get("content", "")[:100].replace("\n", " ")
                print(f"  - CODE BLOCK [{lang}]: {code_preview}...")
            elif etype == "table":
                print(f"  - TABLE (markdown)")
            else:
                preview = elem.get("content", "")[:70].replace("\n", " ")
                print(f"  - {etype.upper()}: {preview}...")
    print("=" * 60 + "\n")


def run_stats() -> None:
    """Display comprehensive index and ingestion statistics."""
    settings = get_settings()
    store = PineconeVectorStore(settings)
    raw_dir = Path(settings.raw_data_dir)
    parsed_dir = Path(settings.parsed_data_dir)

    meta_files = list(raw_dir.glob("*.meta.json"))
    parsed_files = list(parsed_dir.glob("*.json"))

    scraped_count = len(meta_files)
    successful_count = 0
    failed_count = 0

    for mf in meta_files:
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
            if m.get("status_code") == 200:
                successful_count += 1
            else:
                failed_count += 1
        except Exception:
            failed_count += 1

    total_sections = 0
    for pf in parsed_files:
        try:
            p = json.loads(pf.read_text(encoding="utf-8"))
            total_sections += len(p.get("sections", []))
        except Exception:
            pass

    indexed_urls = store.list_indexed_urls()
    total_chunks = store.count()

    print("\n" + "=" * 60)
    print("  INDEX STATISTICS REPORT")
    print("=" * 60)
    print(f"Number of scraped pages:  {scraped_count}")
    print(f"Successful pages (200):   {successful_count}")
    print(f"Failed pages (e.g. 404):  {failed_count}")
    print(f"Total parsed sections:    {total_sections}")
    print(f"Total indexed chunks:     {total_chunks}")
    print(f"Number of indexed URLs:   {len(indexed_urls)}")
    for u in indexed_urls:
        print(f"  - {u}")
    print(f"Pinecone index:           {settings.pinecone_index_name}")
    print(f"Pinecone namespace:       {settings.pinecone_namespace}")
    print(f"Embedding model:          {settings.google_embedding_model}")
    print(f"Latest timestamp:         {datetime.now(timezone.utc).isoformat()}")
    print("=" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kubernetes Docs QA CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Scrape
    scrape_p = subparsers.add_parser("scrape", help="Scrape URLs from urls.txt")
    scrape_p.add_argument("--refresh", action="store_true", help="Force conditional refresh of cached pages")

    # Index
    index_p = subparsers.add_parser("index", help="Index parsed chunks into Pinecone")
    index_p.add_argument("--force", action="store_true", help="Force re-indexing of all pages regardless of fingerprint")

    # Inspect
    inspect_p = subparsers.add_parser("inspect", help="Inspect parsed document sections and elements")
    inspect_p.add_argument("target", help="URL or SHA1 hash of the page to inspect")

    # Stats
    subparsers.add_parser("stats", help="Show vector store and ingestion statistics")

    args = parser.parse_args()

    if args.command == "scrape":
        run_scrape(refresh=args.refresh)
    elif args.command == "index":
        run_index(force=args.force)
    elif args.command == "inspect":
        run_inspect(args.target)
    elif args.command == "stats":
        run_stats()


if __name__ == "__main__":
    main()
