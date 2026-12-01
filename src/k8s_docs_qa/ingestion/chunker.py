"""Structure-aware document chunker for Kubernetes documentation."""

import logging
from typing import List, Optional

from langchain_core.documents import Document

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.models.document_model import (
    ChunkMetadata,
    ElementType,
    ParsedElement,
    ParsedSection,
    StructuredDocument,
)
from k8s_docs_qa.utils.fingerprint_utils import calculate_content_hash
from k8s_docs_qa.utils.text_utils import split_into_sentences

logger = logging.getLogger(__name__)


class StructureAwareChunker:
    """
    Chunks structured documentation sections without crossing heading boundaries,
    preserving code blocks as atomic units and formatting tables/lists cleanly.
    """

    CHUNKER_VERSION = "1.0.0"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.chunk_size = self.settings.chunk_size
        self.embedding_model = self.settings.google_embedding_model

    def _split_long_prose(self, text: str) -> List[str]:
        """Split a long paragraph into chunks around target chunk_size by sentence."""
        if len(text) <= self.chunk_size:
            return [text]

        sentences = split_into_sentences(text)
        chunks: List[str] = []
        current: List[str] = []
        curr_len = 0

        for s in sentences:
            s_len = len(s)
            if curr_len + s_len + 1 > self.chunk_size and current:
                chunks.append(" ".join(current))
                current = [s]
                curr_len = s_len
            else:
                current.append(s)
                curr_len += s_len + 1

        if current:
            chunks.append(" ".join(current))
        return chunks

    def _split_long_list(self, list_text: str) -> List[str]:
        """Split long lists by complete list items."""
        items = list_text.splitlines()
        chunks: List[str] = []
        current: List[str] = []
        curr_len = 0

        for item in items:
            item_len = len(item)
            if curr_len + item_len + 1 > self.chunk_size and current:
                chunks.append("\n".join(current))
                current = [item]
                curr_len = item_len
            else:
                current.append(item)
                curr_len += item_len + 1

        if current:
            chunks.append("\n".join(current))
        return chunks

    def _split_long_table(self, table_text: str) -> List[str]:
        """Split long tables by rows while repeating the header row on split chunks."""
        lines = table_text.splitlines()
        if len(lines) <= 2:
            return [table_text]

        header_lines = lines[:2]  # Header and separator (| ... | and | --- |)
        header_str = "\n".join(header_lines)
        header_len = len(header_str)

        rows = lines[2:]
        chunks: List[str] = []
        current_rows: List[str] = []
        curr_len = header_len

        for r in rows:
            r_len = len(r)
            if curr_len + r_len + 1 > self.chunk_size and current_rows:
                chunk_table = header_str + "\n" + "\n".join(current_rows)
                chunks.append(chunk_table)
                current_rows = [r]
                curr_len = header_len + r_len + 1
            else:
                current_rows.append(r)
                curr_len += r_len + 1

        if current_rows:
            chunks.append(header_str + "\n" + "\n".join(current_rows))

        return chunks

    def _decompose_element_to_blocks(self, elem: ParsedElement) -> List[str]:
        """Convert a single parsed element into text blocks respecting size limits."""
        if elem.element_type == ElementType.CODE_BLOCK:
            # Atomic code block: NEVER split code blocks
            prefix = f"```{elem.language or ''}\n"
            suffix = "\n```"
            return [f"{prefix}{elem.content}{suffix}"]

        elif elem.element_type == ElementType.TABLE:
            if len(elem.content) > self.chunk_size:
                return self._split_long_table(elem.content)
            return [elem.content]

        elif elem.element_type == ElementType.LIST:
            if len(elem.content) > self.chunk_size:
                return self._split_long_list(elem.content)
            return [elem.content]

        elif elem.element_type == ElementType.NOTE:
            return [f"> [NOTE] {elem.content}"]

        else:
            # Paragraph
            if len(elem.content) > self.chunk_size:
                return self._split_long_prose(elem.content)
            return [elem.content]

    def chunk_section(
        self,
        section: ParsedSection,
        doc: StructuredDocument,
        start_chunk_idx: int,
    ) -> List[Document]:
        """Create retrieval chunks for a single section, prefixing with section path."""
        if not section.elements:
            return []

        # Convert elements to blocks
        raw_blocks: List[str] = []
        for elem in section.elements:
            raw_blocks.extend(self._decompose_element_to_blocks(elem))

        if not raw_blocks:
            return []

        # Group blocks up to target chunk_size
        section_prefix = f"Section: {section.section_path}\n\n"
        prefix_len = len(section_prefix)

        grouped_chunks: List[str] = []
        current_blocks: List[str] = []
        curr_len = 0

        for block in raw_blocks:
            is_code = block.startswith("```")
            block_len = len(block)

            # If block alone exceeds chunk size (e.g. an atomic code block)
            if block_len > self.chunk_size:
                if current_blocks:
                    grouped_chunks.append("\n\n".join(current_blocks))
                    current_blocks = []
                    curr_len = 0
                grouped_chunks.append(block)
                continue

            if curr_len + block_len + 2 > self.chunk_size and current_blocks:
                grouped_chunks.append("\n\n".join(current_blocks))
                current_blocks = [block]
                curr_len = block_len
            else:
                current_blocks.append(block)
                curr_len += block_len + 2

        if current_blocks:
            grouped_chunks.append("\n\n".join(current_blocks))

        # Build LangChain Document objects with complete metadata
        documents: List[Document] = []
        chunk_idx = start_chunk_idx

        for chunk_text in grouped_chunks:
            full_embedded_text = f"{section_prefix}{chunk_text}"
            chunk_id = f"{doc.page_id}#{chunk_idx:04d}"
            content_hash = calculate_content_hash(full_embedded_text)

            meta = ChunkMetadata(
                chunk_id=chunk_id,
                url=doc.url,
                title=doc.title,
                section=section.section_path,
                heading_id=section.heading_id,
                chunk_index=chunk_idx,
                content_hash=content_hash,
                parser_version=doc.parser_version,
                chunker_version=self.CHUNKER_VERSION,
                embedding_model=self.embedding_model,
            )

            doc_obj = Document(
                page_content=full_embedded_text,
                metadata=meta.to_dict(),
            )
            documents.append(doc_obj)
            chunk_idx += 1

        return documents

    def chunk_document(self, doc: StructuredDocument) -> List[Document]:
        """Chunk an entire document across all sections with deterministic IDs."""
        all_chunks: List[Document] = []
        chunk_counter = 0

        for section in doc.sections:
            section_chunks = self.chunk_section(section, doc, chunk_counter)
            all_chunks.extend(section_chunks)
            chunk_counter += len(section_chunks)

        return all_chunks
