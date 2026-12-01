"""Data models for structured documents, parsed sections, and chunk metadata."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ElementType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    CODE_BLOCK = "code_block"
    NOTE = "note"


class ParsedElement(BaseModel):
    """An atomic parsed element from a documentation page."""
    element_type: ElementType
    content: str
    language: Optional[str] = None  # For code blocks
    level: Optional[int] = None     # For headings (1-6)
    heading_id: Optional[str] = None  # For headings


class ParsedSection(BaseModel):
    """A logical section within a document, bounded by headings."""
    title: str
    heading_id: str
    level: int = 1
    section_path: str
    elements: List[ParsedElement] = Field(default_factory=list)


class StructuredDocument(BaseModel):
    """Full structured representation of a scraped and parsed web page."""
    url: str
    normalized_url: str
    page_id: str
    title: str
    sections: List[ParsedSection] = Field(default_factory=list)
    raw_content_hash: str
    parser_version: str = "1.0.0"


class ChunkMetadata(BaseModel):
    """Metadata attached to each indexed document chunk."""
    chunk_id: str
    url: str
    title: str
    section: str
    heading_id: str
    chunk_index: int
    content_hash: str
    parser_version: str
    chunker_version: str
    embedding_model: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to a flat dictionary for persistent storage."""
        return self.model_dump()
