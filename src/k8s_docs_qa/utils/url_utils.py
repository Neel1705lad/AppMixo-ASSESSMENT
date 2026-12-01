"""URL normalization, deduplication, and hashing utilities."""

import hashlib
from typing import List, Set, Tuple
from urllib.parse import urlparse, urlunparse


def normalize_url(raw_url: str) -> str:
    """
    Normalize a documentation URL:
    - Strips whitespace.
    - Lowers scheme and netloc.
    - Drops fragment identifier (#...).
    - Normalizes query parameters (drops if empty).
    - Normalizes trailing slashes for directory/page paths (ensures trailing slash if no extension).
    """
    clean_url = raw_url.strip()
    if not clean_url:
        return ""

    parsed = urlparse(clean_url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()

    # Drop fragment
    fragment = ""
    query = parsed.query

    path = parsed.path
    if not path:
        path = "/"
    else:
        # If path does not have an extension (e.g. .html, .pdf) and doesn't end in slash, add trailing slash
        last_segment = path.split("/")[-1]
        if "." not in last_segment and not path.endswith("/"):
            path = path + "/"

    normalized = urlunparse((scheme, netloc, path, parsed.params, query, fragment))
    return normalized


def deduplicate_urls(raw_urls: List[str]) -> Tuple[List[str], List[str]]:
    """
    Deduplicate URLs preserving original order based on normalized form.
    Returns:
        (unique_normalized_urls, skipped_duplicates)
    """
    seen: Set[str] = set()
    unique_urls: List[str] = []
    skipped_duplicates: List[str] = []

    for raw in raw_urls:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue

        normalized = normalize_url(stripped)
        if not normalized:
            continue

        if normalized in seen:
            skipped_duplicates.append(stripped)
        else:
            seen.add(normalized)
            unique_urls.append(normalized)

    return unique_urls, skipped_duplicates


def get_url_sha1(normalized_url: str) -> str:
    """Generate SHA-1 hash of normalized URL for caching."""
    return hashlib.sha1(normalized_url.encode("utf-8")).hexdigest()


def get_page_id(normalized_url: str) -> str:
    """Generate 12-char deterministic page_id from SHA-1 of normalized URL."""
    return get_url_sha1(normalized_url)[:12]
