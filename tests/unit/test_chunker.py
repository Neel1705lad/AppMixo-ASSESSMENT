"""Unit tests for structure-aware chunking, atomic code blocks, and metadata attachment."""

from k8s_docs_qa.ingestion.chunker import StructureAwareChunker
from k8s_docs_qa.ingestion.parser import K8sDocParser
from tests.unit.status import print_test_status


@print_test_status
def test_chunker_attaches_all_required_metadata(test_settings, sample_k8s_html):
    parser = K8sDocParser(test_settings)
    doc = parser.parse_html(
        sample_k8s_html,
        url="https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
        normalized_url="https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
    )

    chunker = StructureAwareChunker(test_settings)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) > 0
    required_keys = {
        "chunk_id", "url", "title", "section", "heading_id",
        "chunk_index", "content_hash", "parser_version",
        "chunker_version", "embedding_model"
    }

    for chunk in chunks:
        assert required_keys.issubset(set(chunk.metadata.keys()))
        assert chunk.metadata["chunk_id"].startswith(f"{doc.page_id}#")
        assert "Section: " in chunk.page_content


@print_test_status
def test_chunker_keeps_code_blocks_atomic(test_settings, sample_code_html):
    parser = K8sDocParser(test_settings)
    doc = parser.parse_html(
        sample_code_html,
        url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
        normalized_url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
    )

    # Use very small chunk size to verify code block is NOT split
    test_settings.chunk_size = 50
    chunker = StructureAwareChunker(test_settings)
    chunks = chunker.chunk_document(doc)

    # Find the YAML manifest chunk
    code_chunk = next((c for c in chunks if "apiVersion: v1" in c.page_content), None)
    assert code_chunk is not None
    assert "targetPort: 9376" in code_chunk.page_content
    assert code_chunk.page_content.count("```yaml") == 1
    assert code_chunk.page_content.count("```") == 2
