"""Unit tests for Scraper caching, robots.txt compliance, and error resilience."""

from unittest.mock import MagicMock, patch
import pytest
import requests

from k8s_docs_qa.ingestion.scraper import PageMetadata, Scraper


def test_scraper_cache_hit_avoids_network(test_settings):
    scraper = Scraper(test_settings)
    url = "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"

    # Seed cache
    meta = PageMetadata(
        url=url,
        normalized_url=url,
        sha1=scraper._get_meta_path("fake").stem,
        status_code=200,
    )
    with patch.object(scraper, "load_cached_metadata", return_value=meta):
        with patch.object(scraper.session, "get") as mock_get:
            result = scraper.scrape_url(url, refresh=False)
            assert result == meta
            mock_get.assert_not_called()


def test_scraper_caches_404_responses(test_settings):
    scraper = Scraper(test_settings)
    broken_url = "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/does-not-exist/"

    mock_resp = MagicMock()
    mock_resp.status_code = 404

    with patch.object(scraper, "_check_robots_permission", return_value=True):
        with patch.object(scraper.session, "get", return_value=mock_resp):
            result = scraper.scrape_url(broken_url)
            assert result is not None
            assert result.status_code == 404


def test_scraper_respects_robots_disallow(test_settings):
    scraper = Scraper(test_settings)
    url = "https://example.com/disallowed/"

    with patch.object(scraper, "_check_robots_permission", return_value=False):
        result = scraper.scrape_url(url)
        assert result is None


def test_scraper_conditional_refresh_304(test_settings):
    scraper = Scraper(test_settings)
    url = "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"
    cached = PageMetadata(
        url=url,
        normalized_url=url,
        sha1="abcdef123456",
        status_code=200,
        etag='"etag123"',
    )

    mock_resp = MagicMock()
    mock_resp.status_code = 304

    with patch.object(scraper, "load_cached_metadata", return_value=cached):
        with patch.object(scraper, "_check_robots_permission", return_value=True):
            with patch.object(scraper.session, "get", return_value=mock_resp) as mock_get:
                result = scraper.scrape_url(url, refresh=True)
                assert result.status_code == 200
                headers_sent = mock_get.call_args[1]["headers"]
                assert headers_sent["If-None-Match"] == '"etag123"'
