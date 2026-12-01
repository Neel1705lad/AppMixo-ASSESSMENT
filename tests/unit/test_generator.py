"""Unit tests for GroqGenerator prompting, structured schema parsing, and retries."""

import pytest
from langchain_core.documents import Document

from k8s_docs_qa.core.exceptions import LLMError
from k8s_docs_qa.models.response_model import LLMAnswer
from k8s_docs_qa.rag.generator import GroqGenerator
from k8s_docs_qa.rag.retriever import NumberedExcerpt
from tests.conftest import FakeStructuredGroqLLM
from tests.unit.status import print_test_status


@print_test_status
def test_generator_successful_grounded_answer(test_settings):
    fake_llm = FakeStructuredGroqLLM(
        canned_answer=LLMAnswer(
            answerable=True,
            answer="Pods are deployable units containing containers.",
            used=[1],
        )
    )
    generator = GroqGenerator(settings=test_settings, llm=fake_llm)

    excerpt = NumberedExcerpt(
        index=1,
        document=Document(page_content="Pods are the smallest deployable units.", metadata={"section": "Pods"}),
        score=0.92,
    )

    ans = generator.generate_answer("What is a Pod?", [excerpt])
    assert ans.answerable is True
    assert "Pods are deployable units" in ans.answer
    assert ans.used == [1]


@print_test_status
def test_generator_unanswerable_refusal(test_settings):
    fake_llm = FakeStructuredGroqLLM(
        canned_answer=LLMAnswer(
            answerable=False,
            answer="The provided excerpts do not mention RBAC.",
            used=[],
        )
    )
    generator = GroqGenerator(settings=test_settings, llm=fake_llm)

    excerpt = NumberedExcerpt(
        index=1,
        document=Document(page_content="Pods are containers.", metadata={"section": "Pods"}),
        score=0.85,
    )

    ans = generator.generate_answer("How to set up RBAC?", [excerpt])
    assert ans.answerable is False
    assert ans.used == []


@print_test_status
def test_generator_no_excerpts_returns_unanswerable(test_settings):
    generator = GroqGenerator(settings=test_settings)
    ans = generator.generate_answer("Any question", [])
    assert ans.answerable is False
    assert ans.used == []
