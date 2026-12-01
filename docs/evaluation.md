# Evaluation Framework

## Dataset

The labeled dataset is `eval/questions.jsonl`. It contains in-scope Kubernetes questions with
expected source URLs, sections, and fact phrases, plus out-of-scope questions. The evaluation script
loads counts from the dataset at runtime; check those counts before comparing runs if the file changes.

## Run

Run these commands from the repository root after setting credentials and indexing the configured
Pinecone namespace:

```powershell
# Retrieval only; calls the configured query embedding service and Pinecone
python scripts/evaluate.py

# Retrieval, refusal, answer, and citation checks; also calls configured Groq
python scripts/evaluate.py --end-to-end

# Machine-readable output
python scripts/evaluate.py --end-to-end --json

# Evaluate several MIN_SCORE thresholds
python scripts/evaluate.py --sweep
```

These are live provider operations and can incur usage charges. Unit tests use local fakes and do not
replace a live retrieval or answer-quality evaluation.

## Reported measures

- **Retrieval:** Hit@1/3/5, retrieval accuracy (Hit@5), mean reciprocal rank, and expected-section hit
  rate. Retrieval hits are evaluated against the case's labeled expected URLs.
- **Refusal:** counts/rates for correctly refused out-of-scope questions, incorrectly refused
  in-scope questions, and incorrectly answered out-of-scope questions.
- **Answer correctness:** expected-fact token overlap heuristic. It is not human-judged factuality.
- **Citations:** URL-based citation precision and in-scope case coverage.
- **Failures:** retrieval misses, pipeline exceptions, false refusals, incorrect out-of-scope answers,
  citation failures, and expected-fact mismatches are collected and printed (or included in JSON).

## Results status and limitations

No live Pinecone/Gemini/Groq benchmark result is currently claimed by this document. Historical
threshold tables belonged to an earlier local embedding/vector-store configuration and must not be
used to represent the current Gemini Embedding 2 / Pinecone deployment. Run the live commands above
to obtain measurements for the currently configured index, namespace, model, and dataset.

The answer-correctness heuristic uses word-token overlap and can miss valid paraphrases or accept
misleading text. Citation URL matching checks that cited pages match the labels; it does not prove
that a cited passage entails every answer claim. Treat the report as a regression signal, then perform
manual review for assessment or deployment decisions.
