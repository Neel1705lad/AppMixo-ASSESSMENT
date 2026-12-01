"""Unit tests for HTML content extraction, cleaning, and code preservation."""

from bs4 import BeautifulSoup

from k8s_docs_qa.ingestion.parser import K8sDocParser
from k8s_docs_qa.models.document_model import ElementType
from tests.unit.status import print_test_status


@print_test_status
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


@print_test_status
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

    expected_code = [
        pre.get_text()
        for pre in BeautifulSoup(sample_code_html, "lxml").select(".td-content pre")
    ]
    assert [element.content for element in code_elements] == expected_code

    yaml_block = code_elements[0].content
    assert "apiVersion: v1" in yaml_block
    assert "  selector:" in yaml_block
    assert "    app.kubernetes.io/name: MyApp" in yaml_block
    assert "    - protocol: TCP" in yaml_block


@print_test_status
def test_parser_preserves_code_boundary_whitespace(test_settings):
    parser = K8sDocParser(test_settings)
    html = (
        "<div class='td-content'><h1>Example</h1>"
        "<pre><code>\n\n  echo hello\n\n</code></pre></div>"
    )

    doc = parser.parse_html(
        html,
        url="https://example.test/docs/example/",
        normalized_url="https://example.test/docs/example/",
    )
    code = next(
        element.content
        for section in doc.sections
        for element in section.elements
        if element.element_type == ElementType.CODE_BLOCK
    )

    assert code == "\n\n  echo hello\n\n"


@print_test_status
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
