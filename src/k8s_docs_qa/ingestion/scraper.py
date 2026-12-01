"""Web scraper for Kubernetes documentation with caching, rate-limiting, and robots.txt."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse
import urllib.robotparser

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.core.exceptions import ScraperError
from k8s_docs_qa.utils.fingerprint_utils import calculate_content_hash
from k8s_docs_qa.utils.url_utils import (
    deduplicate_urls,
    get_url_sha1,
    normalize_url,
)

logger = logging.getLogger(__name__)


@dataclass
class PageMetadata:
    url: str
    normalized_url: str
    sha1: str
    status_code: int
    etag: Optional[str] = None
    last_modified: Optional[str] = None
    fetched_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    content_hash: Optional[str] = None
    content_path: Optional[str] = None


@dataclass
class ScrapeReport:
    total_input_urls: int = 0
    unique_urls: int = 0
    skipped_duplicates: List[str] = field(default_factory=list)
    robots_checks: int = 0
    pages_requested: int = 0
    cache_hits: int = 0
    cached_404_hits: int = 0
    successful_downloads: int = 0
    not_found_urls: List[str] = field(default_factory=list)
    failed_urls: List[Dict[str, str]] = field(default_factory=list)


class Scraper:
    """Robust scraper for Kubernetes documentation."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.raw_dir = Path(self.settings.raw_data_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.settings.user_agent})

        retries = Retry(
            total=self.settings.max_retries,
            backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retries)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        self._last_request_time: Dict[str, float] = {}
        self._robots_parsers: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._crawl_delays: Dict[str, float] = {}
        self._robots_blocked_hosts: Set[str] = set()

    def _get_host(self, url: str) -> str:
        return urlparse(url).netloc.lower()

    def _check_robots_permission(self, url: str, report: ScrapeReport) -> bool:
        host = self._get_host(url)
        if host in self._robots_blocked_hosts:
            return False

        parsed = urlparse(url)
        scheme = parsed.scheme or "https"
        robots_url = f"{scheme}://{host}/robots.txt"

        if host not in self._robots_parsers:
            report.robots_checks += 1
            rp = urllib.robotparser.RobotFileParser()
            rp.set_url(robots_url)
            try:
                logger.info(f"Checking robots.txt at {robots_url}")
                resp = self.session.get(robots_url, timeout=self.settings.request_timeout)
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                    self._robots_parsers[host] = rp
                    crawl_delay = rp.crawl_delay(self.settings.user_agent)
                    self._crawl_delays[host] = (
                        float(crawl_delay)
                        if crawl_delay is not None
                        else self.settings.scraper_delay
                    )
                elif resp.status_code == 404:
                    self._robots_parsers[host] = None
                    self._crawl_delays[host] = self.settings.scraper_delay
                else:
                    logger.warning(
                        f"Robots.txt returned status {resp.status_code}; skipping host {host}"
                    )
                    self._robots_blocked_hosts.add(host)
                    return False
            except Exception as e:
                logger.warning(f"Failed to fetch robots.txt for {host}: {e}")
                self._robots_blocked_hosts.add(host)
                return False

        cached_parser = self._robots_parsers.get(host)
        if cached_parser is not None:
            can_fetch = cached_parser.can_fetch(self.settings.user_agent, url)
            return bool(can_fetch)
        return True

    def _apply_rate_limit(self, host: str) -> None:
        delay = self._crawl_delays.get(host, self.settings.scraper_delay)
        last_time = self._last_request_time.get(host, 0.0)
        elapsed = time.time() - last_time
        if elapsed < delay:
            time.sleep(delay - elapsed)
        self._last_request_time[host] = time.time()

    def _get_meta_path(self, sha1: str) -> Path:
        return self.raw_dir / f"{sha1}.meta.json"

    def _get_html_path(self, sha1: str) -> Path:
        return self.raw_dir / f"{sha1}.html"

    def load_cached_metadata(self, sha1: str) -> Optional[PageMetadata]:
        meta_path = self._get_meta_path(sha1)
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                return PageMetadata(**data)
            except Exception as e:
                logger.warning(f"Error reading cache metadata for {sha1}: {e}")
        return None

    def save_cache(
        self,
        meta: PageMetadata,
        content: Optional[str] = None,
    ) -> None:
        meta_path = self._get_meta_path(meta.sha1)
        meta_path.write_text(
            json.dumps(meta.__dict__, indent=2), encoding="utf-8"
        )
        if content is not None:
            html_path = self._get_html_path(meta.sha1)
            html_path.write_text(content, encoding="utf-8")

    def scrape_url(
        self,
        url: str,
        refresh: bool = False,
        report: Optional[ScrapeReport] = None,
    ) -> Optional[PageMetadata]:
        report = report or ScrapeReport()
        normalized = normalize_url(url)
        sha1 = get_url_sha1(normalized)
        host = self._get_host(normalized)

        # Check existing cache
        cached_meta = self.load_cached_metadata(sha1)
        if cached_meta and not refresh:
            if cached_meta.status_code == 404:
                report.cached_404_hits += 1
                report.not_found_urls.append(normalized)
                return cached_meta
            elif cached_meta.status_code == 200:
                report.cache_hits += 1
                return cached_meta

        # Check robots.txt permissions
        if not self._check_robots_permission(normalized, report):
            msg = f"Forbidden by robots.txt or host unreachable: {normalized}"
            logger.warning(msg)
            report.failed_urls.append({"url": normalized, "reason": msg})
            return None

        # Prepare request headers
        headers: Dict[str, str] = {}
        if refresh and cached_meta and cached_meta.status_code == 200:
            if cached_meta.etag:
                headers["If-None-Match"] = cached_meta.etag
            if cached_meta.last_modified:
                headers["If-Modified-Since"] = cached_meta.last_modified

        self._apply_rate_limit(host)
        report.pages_requested += 1

        try:
            logger.info(f"Fetching {normalized} (refresh={refresh})")
            resp = self.session.get(
                normalized,
                headers=headers,
                timeout=self.settings.request_timeout,
            )

            # Handle 304 Not Modified
            if resp.status_code == 304 and cached_meta:
                logger.info(f"304 Not Modified for {normalized}")
                report.cache_hits += 1
                cached_meta.fetched_at = datetime.now(timezone.utc).isoformat()
                self.save_cache(cached_meta)
                return cached_meta

            # Handle 404
            if resp.status_code == 404:
                logger.warning(f"404 Not Found: {normalized}")
                meta = PageMetadata(
                    url=url,
                    normalized_url=normalized,
                    sha1=sha1,
                    status_code=404,
                )
                self.save_cache(meta)
                report.not_found_urls.append(normalized)
                return meta

            resp.raise_for_status()

            # Successful 200 OK
            html_text = resp.text
            content_hash = calculate_content_hash(html_text)
            html_path = self._get_html_path(sha1)

            meta = PageMetadata(
                url=url,
                normalized_url=normalized,
                sha1=sha1,
                status_code=resp.status_code,
                etag=resp.headers.get("ETag"),
                last_modified=resp.headers.get("Last-Modified"),
                content_hash=content_hash,
                content_path=str(html_path),
            )
            self.save_cache(meta, content=html_text)
            report.successful_downloads += 1
            return meta

        except Exception as e:
            logger.error(f"Error fetching {normalized}: {e}")
            report.failed_urls.append({"url": normalized, "reason": str(e)})
            return None

    def scrape_all(
        self,
        urls: Optional[List[str]] = None,
        refresh: bool = False,
    ) -> Tuple[List[PageMetadata], ScrapeReport]:
        """Scrape all URLs from list or urls.txt, handling duplicates, robots.txt, and caching."""
        report = ScrapeReport()
        if urls is None:
            urls_file = Path(self.settings.urls_file)
            if not urls_file.exists():
                raise ScraperError(f"URLs file not found: {urls_file}")
            urls = urls_file.read_text(encoding="utf-8").splitlines()

        report.total_input_urls = len(urls)
        unique_urls, skipped = deduplicate_urls(urls)
        report.unique_urls = len(unique_urls)
        report.skipped_duplicates = skipped

        results: List[PageMetadata] = []
        for url in unique_urls:
            meta = self.scrape_url(url, refresh=refresh, report=report)
            if meta:
                results.append(meta)

        return results, report
