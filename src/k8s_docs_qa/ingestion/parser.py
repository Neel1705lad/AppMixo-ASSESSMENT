"""HTML parser and structured content extractor for Kubernetes documentation."""

import json
import logging
from pathlib import Path
import re
from typing import List, Optional

from bs4 import BeautifulSoup, NavigableString, Tag

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.core.exceptions import ParserError
from k8s_docs_qa.models.document_model import (
    ElementType,
    ParsedElement,
    ParsedSection,
    StructuredDocument,
)
from k8s_docs_qa.utils.fingerprint_utils import calculate_content_hash
from k8s_docs_qa.utils.text_utils import clean_code, clean_prose
from k8s_docs_qa.utils.url_utils import get_page_id, get_url_sha1

logger = logging.getLogger(__name__)


class K8sDocParser:
    """Parses scraped Kubernetes HTML docs into structured sections and elements."""

    PARSER_VERSION = "1.0.0"

    PRIMARY_SELECTOR = "div.td-content"
    FALLBACK_SELECTORS = ["main", "article", "body"]

    UNWANTED_SELECTORS = [
        "nav", "header", "footer", ".sidebar", "#td-sidebar-menu",
        ".td-breadcrumbs", ".td-toc", "#toc", ".feedback-widget",
        ".feedback--prompt", ".feedback--yes", ".feedback--no",
        ".copy-button", ".btn-copy", "script", "style", "noscript",
        "a.anchorjs-link", "a.headerlink", ".banner", ".ad-container",
        ".search-box", "#search",
    ]

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.parsed_dir = Path(self.settings.parsed_data_dir)
        self.parsed_dir.mkdir(parents=True, exist_ok=True)

    def _clean_unwanted_tags(self, container: Tag) -> None:
        """Strip navigation, footers, scripts, and clutter from content root."""
        for selector in self.UNWANTED_SELECTORS:
            for element in container.select(selector):
                element.decompose()

    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title from H1 or document title tag."""
        h1 = soup.find("h1")
        if h1 and h1.get_text(strip=True):
            return clean_prose(h1.get_text())
        title_tag = soup.find("title")
        if title_tag and title_tag.get_text(strip=True):
            raw = title_tag.get_text(strip=True)
            return raw.split("|")[0].split("-")[0].strip()
        return "Kubernetes Documentation"

    def _extract_table_content(self, table: Tag) -> str:
        """Extract table as clean markdown representation."""
        rows = table.find_all("tr")
        if not rows:
            return ""

        table_lines: List[str] = []
        headers: List[str] = []
        first_row = rows[0]
        header_cells = first_row.find_all(["th", "td"])
        headers = [clean_prose(cell.get_text()) for cell in header_cells]

        if headers:
            table_lines.append("| " + " | ".join(headers) + " |")
            table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

        start_idx = 1 if header_cells and first_row.find("th") else 0
        for row in rows[start_idx:]:
            cells = row.find_all(["td", "th"])
            cell_texts = [clean_prose(cell.get_text()) for cell in cells]
            if cell_texts and any(cell_texts):
                table_lines.append("| " + " | ".join(cell_texts) + " |")

        return "\n".join(table_lines)

    def _extract_list_items(self, list_tag: Tag, indent: int = 0) -> List[str]:
        """Extract ordered or unordered list items preserving nested list structure."""
        items: List[str] = []
        is_ordered = list_tag.name == "ol"

        idx = 1
        for child in list_tag.find_all("li", recursive=False):
            prefix = f"{'  ' * indent}{idx}. " if is_ordered else f"{'  ' * indent}- "
            direct_text = []
            nested_blocks = []

            for elem in child.children:
                if isinstance(elem, NavigableString):
                    direct_text.append(str(elem))
                elif isinstance(elem, Tag):
                    if elem.name in ("ol", "ul"):
                        nested_blocks.extend(self._extract_list_items(elem, indent=indent + 1))
                    elif elem.name == "pre":
                        # Code block inside list item
                        code = clean_code(elem.get_text())
                        code_lines = [f"{'  ' * (indent + 1)}{line}" for line in code.splitlines()]
                        nested_blocks.append("\n".join(code_lines))
                    else:
                        direct_text.append(elem.get_text())

            full_direct = clean_prose(" ".join(direct_text))
            if full_direct:
                items.append(f"{prefix}{full_direct}")
            items.extend(nested_blocks)
            idx += 1

        return items

    def _detect_code_language(self, pre_tag: Tag) -> Optional[str]:
        """Detect code block language from class names (e.g., language-yaml, language-bash)."""
        code_tag = pre_tag.find("code")
        classes = pre_tag.get("class", [])
        if code_tag and code_tag.get("class"):
            classes.extend(code_tag.get("class"))

        for c in classes:
            match = re.match(r"(?:language|lang)-([a-zA-Z0-9_-]+)", c)
            if match:
                return match.group(1).lower()
        return None

    def parse_html(
        self,
        html_content: str,
        url: str,
        normalized_url: str,
    ) -> StructuredDocument:
        """Parse raw HTML into a StructuredDocument with hierarchical sections."""
        try:
            soup = BeautifulSoup(html_content, "lxml")
        except Exception:
            soup = BeautifulSoup(html_content, "html.parser")

        title = self._extract_title(soup)
        page_id = get_page_id(normalized_url)
        content_hash = calculate_content_hash(html_content)

        # Locate primary content container
        content_root = soup.select_one(self.PRIMARY_SELECTOR)
        if not content_root:
            for fallback in self.FALLBACK_SELECTORS:
                content_root = soup.select_one(fallback)
                if content_root:
                    break

        if not content_root:
            raise ParserError(f"Could not locate documentation content in {url}")

        self._clean_unwanted_tags(content_root)

        sections: List[ParsedSection] = []
        current_section = ParsedSection(
            title=title,
            heading_id="overview",
            level=1,
            section_path=title,
            elements=[],
        )

        heading_stack: List[tuple[int, str]] = [(1, title)]

        for child in content_root.descendants:
            if not isinstance(child, Tag):
                continue

            # Process headings (H1-H6)
            if child.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                level = int(child.name[1])
                h_text = clean_prose(child.get_text())
                if not h_text:
                    continue

                h_id = child.get("id") or re.sub(r"[^a-z0-9_-]+", "-", h_text.lower()).strip("-")

                # If current section has content or this is a new sub-heading, push current section
                if current_section.elements:
                    sections.append(current_section)

                # Maintain heading stack for section path
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, h_text))

                section_path = " > ".join(t for _, t in heading_stack)

                current_section = ParsedSection(
                    title=h_text,
                    heading_id=h_id,
                    level=level,
                    section_path=section_path,
                    elements=[],
                )
                continue

            # Check direct top-level blocks inside content_root to prevent duplicate processing
            parent_tag = child.parent
            if parent_tag and parent_tag.name in ("pre", "table", "ul", "ol", "blockquote"):
                # Handled by container element
                continue

            # Process code blocks
            if child.name == "pre":
                raw_code = child.get_text()
                preserved_code = clean_code(raw_code)
                if preserved_code:
                    lang = self._detect_code_language(child)
                    current_section.elements.append(
                        ParsedElement(
                            element_type=ElementType.CODE_BLOCK,
                            content=preserved_code,
                            language=lang,
                        )
                    )
                continue

            # Process tables
            if child.name == "table":
                table_md = self._extract_table_content(child)
                if table_md.strip():
                    current_section.elements.append(
                        ParsedElement(
                            element_type=ElementType.TABLE,
                            content=table_md,
                        )
                    )
                continue

            # Process lists
            if child.name in ("ul", "ol"):
                items = self._extract_list_items(child)
                if items:
                    current_section.elements.append(
                        ParsedElement(
                            element_type=ElementType.LIST,
                            content="\n".join(items),
                        )
                    )
                continue

            # Process notes, callouts, alerts
            classes = child.get("class", [])
            if any("alert" in c or "note" in c or "warning" in c for c in classes) or child.name == "blockquote":
                note_text = clean_prose(child.get_text())
                if note_text:
                    current_section.elements.append(
                        ParsedElement(
                            element_type=ElementType.NOTE,
                            content=note_text,
                        )
                    )
                continue

            # Process paragraphs
            if child.name == "p":
                p_text = clean_prose(child.get_text())
                if p_text:
                    current_section.elements.append(
                        ParsedElement(
                            element_type=ElementType.PARAGRAPH,
                            content=p_text,
                        )
                    )
                continue

        if current_section.elements:
            sections.append(current_section)

        doc = StructuredDocument(
            url=url,
            normalized_url=normalized_url,
            page_id=page_id,
            title=title,
            sections=sections,
            raw_content_hash=content_hash,
            parser_version=self.PARSER_VERSION,
        )

        # Save parsed json
        sha1 = get_url_sha1(normalized_url)
        json_path = self.parsed_dir / f"{sha1}.json"
        json_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")

        return doc
