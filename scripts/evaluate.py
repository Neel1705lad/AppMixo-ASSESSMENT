#!/usr/bin/env python3
"""Evaluation framework measuring retrieval accuracy, refusal reliability, and citation fidelity."""

import argparse
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional

# Add src to pythonpath
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from k8s_docs_qa.core.config import get_settings
from k8s_docs_qa.core.logging_config import setup_logging
from k8s_docs_qa.rag.rag_service import RAGService
from k8s_docs_qa.rag.retriever import DocumentRetriever
from k8s_docs_qa.utils.url_utils import normalize_url

logger = logging.getLogger(__name__)


def resolve_dataset_path(dataset_path: str | Path, working_directory: Path | None = None) -> Path:
    """Resolve relative dataset paths from the current directory or project root."""
    path = Path(dataset_path)
    if path.is_absolute():
        return path

    cwd_path = (working_directory or Path.cwd()) / path
    if cwd_path.exists():
        return cwd_path

    return project_root / path


@dataclass
class EvalCase:
    question: str
    in_scope: bool
    expected_urls: List[str]
    expected_section: Optional[str]
    expected_facts: List[str]


@dataclass
class EvalMetrics:
    total_questions: int = 0
    in_scope_count: int = 0
    out_of_scope_count: int = 0

    # Retrieval
    hit_at_1: float = 0.0
    hit_at_3: float = 0.0
    hit_at_5: float = 0.0
    retrieval_accuracy: float = 0.0
    mrr: float = 0.0
    section_hit_rate: float = 0.0

    # Refusal
    correctly_refused_out_of_scope_count: int = 0
    incorrectly_refused_in_scope_count: int = 0
    incorrectly_answered_out_of_scope_count: int = 0
    correct_refusal_rate: float = 0.0
    false_refusal_rate: float = 0.0
    out_of_scope_answer_rate: float = 0.0

    # Citations & Answers
    citation_precision: float = 0.0
    citation_coverage: float = 0.0
    unsupported_answer_rate: float = 0.0
    answer_correctness_rate: float = 0.0
    fact_correctness_rate: float = 0.0

    failures: List[Dict[str, Any]] = field(default_factory=list)


def load_dataset(dataset_path: Path) -> List[EvalCase]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    cases = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        cases.append(
            EvalCase(
                question=item["question"],
                in_scope=item["in_scope"],
                expected_urls=[normalize_url(u) for u in item.get("expected_urls", [])],
                expected_section=item.get("expected_section"),
                expected_facts=item.get("expected_facts", []),
            )
        )
    return cases


def _fact_matches(answer: str, expected_fact: str) -> bool:
    answer_tokens = set(re.findall(r"[a-z0-9]+", answer.lower()))
    fact_tokens = set(re.findall(r"[a-z0-9]+", expected_fact.lower()))
    if not fact_tokens:
        return False
    overlap = len(answer_tokens & fact_tokens) / len(fact_tokens)
    return overlap >= 0.6


def evaluate_retrieval(
    cases: List[EvalCase],
    retriever: DocumentRetriever,
    min_score: float = 0.70,
) -> EvalMetrics:
    """Evaluate retrieval metrics (Hit@K, MRR, Section Hit) across dataset."""
    metrics = EvalMetrics(total_questions=len(cases))
    in_scope_cases = [c for c in cases if c.in_scope]
    metrics.in_scope_count = len(in_scope_cases)
    metrics.out_of_scope_count = len(cases) - len(in_scope_cases)

    hit_1 = 0
    hit_3 = 0
    hit_5 = 0
    reciprocal_ranks = []
    section_hits = 0

    for c in in_scope_cases:
        excerpts = retriever.retrieve(query=c.question, top_k=5, min_score=min_score)
        retrieved_urls = [normalize_url(e.document.metadata.get("url", "")) for e in excerpts]
        retrieved_sections = [e.document.metadata.get("section", "") for e in excerpts]

        # Calculate hits
        found_rank = 0
        for rank, url in enumerate(retrieved_urls, 1):
            if url in c.expected_urls:
                found_rank = rank
                break

        if found_rank == 1:
            hit_1 += 1
        if 1 <= found_rank <= 3:
            hit_3 += 1
        if 1 <= found_rank <= 5:
            hit_5 += 1

        reciprocal_ranks.append(1.0 / found_rank if found_rank > 0 else 0.0)

        # Section hit
        if c.expected_section and any(c.expected_section.lower() in s.lower() for s in retrieved_sections):
            section_hits += 1
        elif not c.expected_section and found_rank > 0:
            section_hits += 1

        if found_rank == 0:
            metrics.failures.append({
                "type": "retrieval_miss",
                "question": c.question,
                "expected_urls": c.expected_urls,
                "retrieved_top_urls": retrieved_urls[:3],
                "retrieved_scores": [e.score for e in excerpts[:3]],
            })

    total_in = len(in_scope_cases) or 1
    metrics.hit_at_1 = round(hit_1 / total_in, 4)
    metrics.hit_at_3 = round(hit_3 / total_in, 4)
    metrics.hit_at_5 = round(hit_5 / total_in, 4)
    metrics.retrieval_accuracy = metrics.hit_at_5
    metrics.mrr = round(sum(reciprocal_ranks) / total_in, 4)
    metrics.section_hit_rate = round(section_hits / total_in, 4)

    return metrics


def evaluate_end_to_end(
    cases: List[EvalCase],
    rag_service: RAGService,
) -> EvalMetrics:
    """Run full end-to-end evaluation testing retrieval, refusal, citations, and grounded answers."""
    metrics = evaluate_retrieval(cases, rag_service.retriever, rag_service.settings.min_score)

    correct_refusals = 0
    false_refusals = 0
    out_of_scope_answers = 0
    valid_citations = 0
    total_citations = 0
    correct_answers = 0
    citation_covered_cases = 0

    for c in cases:
        try:
            resp = rag_service.answer_question(c.question)
        except Exception as e:
            logger.error(f"Error answering '{c.question}': {e}")
            metrics.failures.append({
                "type": "pipeline_error",
                "question": c.question,
                "error": str(e),
            })
            continue

        if not c.in_scope:
            if resp.refused:
                correct_refusals += 1
                metrics.correctly_refused_out_of_scope_count += 1
            else:
                out_of_scope_answers += 1
                metrics.incorrectly_answered_out_of_scope_count += 1
                metrics.failures.append({
                    "type": "unwanted_out_of_scope_answer",
                    "question": c.question,
                    "answer": resp.answer,
                })
        else:
            if resp.refused:
                false_refusals += 1
                metrics.incorrectly_refused_in_scope_count += 1
                metrics.failures.append({
                    "type": "false_refusal",
                    "question": c.question,
                    "reason": resp.refusal_reason,
                })
            else:
                # Check citations
                valid_case_citations = 0
                for src in resp.sources:
                    total_citations += 1
                    if normalize_url(src.url) in c.expected_urls:
                        valid_citations += 1
                        valid_case_citations += 1
                if valid_case_citations:
                    citation_covered_cases += 1
                else:
                    metrics.failures.append({
                        "type": "missing_or_unexpected_citation",
                        "question": c.question,
                        "expected_urls": c.expected_urls,
                    })

                ans_text = (resp.answer or "").lower()
                matched_facts = [
                    fact for fact in c.expected_facts if _fact_matches(ans_text, fact)
                ]
                required_facts = max(1, (len(c.expected_facts) + 1) // 2)
                if c.expected_facts and len(matched_facts) >= required_facts:
                    correct_answers += 1
                else:
                    metrics.failures.append({
                        "type": "answer_facts_not_matched",
                        "question": c.question,
                        "expected_facts": c.expected_facts,
                        "matched_facts": matched_facts,
                    })

    out_count = metrics.out_of_scope_count or 1
    in_count = metrics.in_scope_count or 1

    metrics.correct_refusal_rate = round(correct_refusals / out_count, 4)
    metrics.false_refusal_rate = round(false_refusals / in_count, 4)
    metrics.out_of_scope_answer_rate = round(out_of_scope_answers / out_count, 4)
    metrics.unsupported_answer_rate = metrics.out_of_scope_answer_rate
    metrics.citation_precision = round(valid_citations / (total_citations or 1), 4)
    metrics.citation_coverage = round(citation_covered_cases / in_count, 4)
    metrics.answer_correctness_rate = round(correct_answers / in_count, 4)
    metrics.fact_correctness_rate = round(correct_answers / in_count, 4)

    return metrics


def run_threshold_sweep(cases: List[EvalCase], retriever: DocumentRetriever) -> None:
    """Sweep MIN_SCORE thresholds from 0.50 to 0.85 to calibrate precision vs recall."""
    print("\n--- MIN_SCORE THRESHOLD SWEEP ---")
    print(f"{'Threshold':<12} | {'Hit@1':<8} | {'Hit@3':<8} | {'Hit@5':<8} | {'MRR':<8} | {'Section Hit':<12}")
    print("-" * 65)

    thresholds = [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    for th in thresholds:
        m = evaluate_retrieval(cases, retriever, min_score=th)
        print(f"{th:<12.2f} | {m.hit_at_1:<8.4f} | {m.hit_at_3:<8.4f} | {m.hit_at_5:<8.4f} | {m.mrr:<8.4f} | {m.section_hit_rate:<12.4f}")
    print("-" * 65 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline accuracy and refusal rates.")
    parser.add_argument("--dataset", default="eval/questions.jsonl", help="Path to JSONL questions file")
    parser.add_argument("--end-to-end", action="store_true", help="Run full LLM generation & citation evaluation")
    parser.add_argument("--sweep", action="store_true", help="Run MIN_SCORE calibration sweep")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(log_level="WARNING")
    dataset_path = resolve_dataset_path(args.dataset)
    cases = load_dataset(dataset_path)

    retriever = DocumentRetriever(settings=settings)

    if args.sweep:
        run_threshold_sweep(cases, retriever)
        return

    if args.end_to_end:
        rag_service = RAGService(settings=settings, retriever=retriever)
        metrics = evaluate_end_to_end(cases, rag_service)
    else:
        metrics = evaluate_retrieval(cases, retriever, settings.min_score)

    if args.json:
        print(json.dumps(metrics.__dict__, indent=2))
        return

    print("\n" + "=" * 65)
    print("  KUBERNETES RAG EVALUATION REPORT")
    print("=" * 65)
    print(f"Total Questions:         {metrics.total_questions}")
    print(f"  - In-Scope:            {metrics.in_scope_count}")
    print(f"  - Out-of-Scope:        {metrics.out_of_scope_count}")
    print("-" * 65)
    print("RETRIEVAL METRICS:")
    print(f"  Hit@1:                 {metrics.hit_at_1 * 100:.1f}%")
    print(f"  Hit@3:                 {metrics.hit_at_3 * 100:.1f}%")
    print(f"  Hit@5:                 {metrics.hit_at_5 * 100:.1f}%")
    print(f"  Retrieval Accuracy:    {metrics.retrieval_accuracy * 100:.1f}% (Hit@5)")
    print(f"  MRR:                   {metrics.mrr:.4f}")
    print(f"  Section Hit Rate:      {metrics.section_hit_rate * 100:.1f}%")

    if args.end_to_end:
        print("-" * 65)
        print("REFUSAL & CITATION METRICS:")
        print(f"  Correct Refusal Rate:  {metrics.correct_refusal_rate * 100:.1f}%")
        print(
            "  Correctly Refused OOS: "
            f"{metrics.correctly_refused_out_of_scope_count}/{metrics.out_of_scope_count}"
        )
        print(
            "  Incorrectly Refused:  "
            f"{metrics.incorrectly_refused_in_scope_count}/{metrics.in_scope_count}"
        )
        print(
            "  Incorrect OOS Answers: "
            f"{metrics.incorrectly_answered_out_of_scope_count}/{metrics.out_of_scope_count}"
        )
        print(f"  False Refusal Rate:    {metrics.false_refusal_rate * 100:.1f}%")
        print(f"  Out-of-Scope Answered: {metrics.out_of_scope_answer_rate * 100:.1f}%")
        print(f"  Citation Precision:    {metrics.citation_precision * 100:.1f}%")
        print(f"  Citation Coverage:     {metrics.citation_coverage * 100:.1f}%")
        print(f"  Answer Correctness:    {metrics.answer_correctness_rate * 100:.1f}% (expected-fact overlap heuristic)")
        print(f"  Fact Correctness Rate: {metrics.fact_correctness_rate * 100:.1f}%")

    if metrics.failures:
        print("-" * 65)
        print(f"FAILURES DETECTED: {len(metrics.failures)}")
        for fail in metrics.failures:
            print(f"  - [{fail.get('type')}] Q: {fail.get('question')}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
