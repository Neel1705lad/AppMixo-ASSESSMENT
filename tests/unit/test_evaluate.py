"""Offline tests for labeled retrieval and end-to-end evaluation metrics."""

from pathlib import Path
import sys
from types import SimpleNamespace

from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from evaluate import EvalCase, evaluate_end_to_end, load_dataset, project_root, resolve_dataset_path
from k8s_docs_qa.models.response_model import AskResponse, SourceResponse
from tests.unit.status import print_test_status

POD_URL = "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/"
DEPLOYMENT_URL = (
    "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/controllers/deployment/"
)


class FakeEvaluationRetriever:
    def retrieve(self, query: str, top_k: int, min_score: float):
        if query == "What is a Pod?":
            url, section = POD_URL, "Pods"
        elif query == "What is a Deployment?":
            url, section = DEPLOYMENT_URL, "Deployments"
        else:
            return []
        return [
            SimpleNamespace(
                document=Document(
                    page_content="Labeled fixture excerpt.",
                    metadata={"url": url, "section": section},
                ),
                score=0.82,
            )
        ]


class FakeEvaluationRAG:
    def __init__(self) -> None:
        self.retriever = FakeEvaluationRetriever()
        self.settings = SimpleNamespace(min_score=0.7)

    def answer_question(self, question: str) -> AskResponse:
        responses = {
            "What is a Pod?": AskResponse(
                question=question,
                refused=False,
                answer="A Pod is the smallest deployable unit.",
                sources=[
                    SourceResponse(
                        url=POD_URL,
                        title="Pods",
                        section="Pods",
                        anchor_url=POD_URL,
                        score=0.82,
                    )
                ],
            ),
            "What is a Deployment?": AskResponse(
                question=question,
                refused=True,
                answer=None,
                refusal_reason="no_relevant_content",
                sources=[],
            ),
            "Who is the Prime Minister of India?": AskResponse(
                question=question,
                refused=True,
                answer=None,
                refusal_reason="no_relevant_content",
                sources=[],
            ),
            "How do I write Python?": AskResponse(
                question=question,
                refused=False,
                answer="Python is a programming language.",
                sources=[],
            ),
        }
        return responses[question]


@print_test_status
def test_dataset_has_expected_scope_counts():
    dataset = load_dataset(Path("eval/questions.jsonl"))
    assert len(dataset) == 32
    assert sum(case.in_scope for case in dataset) == 22
    assert sum(not case.in_scope for case in dataset) == 10


@print_test_status
def test_default_dataset_resolves_when_run_from_scripts_directory():
    dataset_path = resolve_dataset_path(
        "eval/questions.jsonl",
        working_directory=project_root / "scripts",
    )

    assert dataset_path == project_root / "eval" / "questions.jsonl"
    assert dataset_path.is_file()


@print_test_status
def test_end_to_end_metrics_count_refusals_answers_and_failures():
    cases = [
        EvalCase(
            question="What is a Pod?",
            in_scope=True,
            expected_urls=[POD_URL],
            expected_section="Pods",
            expected_facts=["smallest deployable unit"],
        ),
        EvalCase(
            question="What is a Deployment?",
            in_scope=True,
            expected_urls=[DEPLOYMENT_URL],
            expected_section="Deployments",
            expected_facts=["manages a set of Pods"],
        ),
        EvalCase(
            question="Who is the Prime Minister of India?",
            in_scope=False,
            expected_urls=[],
            expected_section=None,
            expected_facts=[],
        ),
        EvalCase(
            question="How do I write Python?",
            in_scope=False,
            expected_urls=[],
            expected_section=None,
            expected_facts=[],
        ),
    ]

    metrics = evaluate_end_to_end(cases, FakeEvaluationRAG())

    assert metrics.total_questions == 4
    assert metrics.retrieval_accuracy == 1.0
    assert metrics.answer_correctness_rate == 0.5
    assert metrics.correctly_refused_out_of_scope_count == 1
    assert metrics.incorrectly_refused_in_scope_count == 1
    assert metrics.incorrectly_answered_out_of_scope_count == 1
    assert metrics.correct_refusal_rate == 0.5
    assert metrics.false_refusal_rate == 0.5
    assert metrics.out_of_scope_answer_rate == 0.5
    assert any(failure["type"] == "unwanted_out_of_scope_answer" for failure in metrics.failures)
