"""Unit tests for HTML content extraction, cleaning, and code preservation."""

from k8s_docs_qa.ingestion.parser import K8sDocParser
from k8s_docs_qa.models.document_model import ElementType


def test_parser_strips_nav_and_footer(test_settings, sample_k8s_html):
    parser = K8sDocParser(test_settings)
    doc = parser.parse_html(
        sample_k8s_html,
        url="https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
        normalized_url="https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
    )

    assert doc.title == "Pods"
    all_text = " ".join(elem.content for sec in doc.sections for elem in sec.elements)
    assert "Kubernetes Home" not in all_text  # Nav removed
    assert "The Kubernetes Authors" not in all_text  # Footer removed
    assert "Was this page helpful?" not in all_text  # Feedback widget removed


def test_parser_preserves_code_indentation_exactly(test_settings, sample_code_html):
    parser = K8sDocParser(test_settings)
    doc = parser.parse_html(
        sample_code_html,
        url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
        normalized_url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
    )

    code_elements = [
        elem for sec in doc.sections for elem in sec.elements
        if elem.element_type == ElementType.CODE_BLOCK
    ]
    assert len(code_elements) >= 1

    yaml_block = code_elements[0].content
    assert "apiVersion: v1" in yaml_block
    assert "  selector:" in yaml_block
    assert "    app.kubernetes.io/name: MyApp" in yaml_block
    assert "    - protocol: TCP" in yaml_block


def test_parser_preserves_tables(test_settings, sample_table_html):
    parser = K8sDocParser(test_settings)
    doc = parser.parse_html(
        sample_table_html,
        url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
        normalized_url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
    )

    table_elements = [
        elem for sec in doc.sections for elem in sec.elements
        if elem.element_type == ElementType.TABLE
    ]
    assert len(table_elements) == 1
    table_content = table_elements[0].content
    assert "| Type | Description |" in table_content
    assert "| ClusterIP |" in table_content
    assert "| NodePort |" in table_content
