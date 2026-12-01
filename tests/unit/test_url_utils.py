"""Unit tests for URL normalization, deduplication, and hashing."""

import pytest
from k8s_docs_qa.utils.url_utils import (
    deduplicate_urls,
    get_page_id,
    get_url_sha1,
    normalize_url,
)
from tests.unit.status import print_test_status


@print_test_status
def test_normalize_url_drops_fragment():
    url = "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/#defining-a-service"
    normalized = normalize_url(url)
    assert "#" not in normalized
    assert normalized == "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/"


@print_test_status
def test_normalize_url_ensures_trailing_slash():
    url = "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service"
    normalized = normalize_url(url)
    assert normalized == "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/"


@print_test_status
def test_normalize_url_preserves_file_extension():
    url = "https://example.com/docs/file.html"
    normalized = normalize_url(url)
    assert normalized.endswith(".html")
    assert not normalized.endswith(".html/")


@print_test_status
def test_deduplicate_urls_preserves_order():
    urls = [
        "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service",
        "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
        "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/#defining-a-service",
        "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
    ]
    unique, skipped = deduplicate_urls(urls)
    assert len(unique) == 2
    assert unique[0] == "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/"
    assert unique[1] == "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"
    assert len(skipped) == 2


@print_test_status
def test_get_page_id_deterministic():
    url = "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"
    page_id1 = get_page_id(url)
    page_id2 = get_page_id(url)
    assert page_id1 == page_id2
    assert len(page_id1) == 12
