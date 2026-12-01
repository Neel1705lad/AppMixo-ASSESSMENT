"""Content and document fingerprinting utilities for incremental indexing."""

import hashlib
import json
from typing import Any


def calculate_content_hash(text: str) -> str:
    """Compute SHA-256 hash of a raw text string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def calculate_page_fingerprint(
    parsed_content: Any,
    parser_version: str,
    chunker_version: str,
    embedding_model: str,
) -> str:
    """
    Calculate a SHA-256 fingerprint over structured page content combined with
    pipeline versions and embedding model to detect changes requiring re-indexing.
    """
    if isinstance(parsed_content, (dict, list)):
        serialized_content = json.dumps(parsed_content, sort_keys=True, ensure_ascii=False)
    else:
        serialized_content = str(parsed_content)

    payload = f"{serialized_content}|{parser_version}|{chunker_version}|{embedding_model}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
