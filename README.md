# Kubernetes Documentation RAG Application

A documentation-grounded Retrieval-Augmented Generation (RAG) service for the fixed Kubernetes
documentation pages in `urls.txt`. The API can refuse when the retrieved content does not support
an answer; prompt instructions and citations reduce hallucination risk but cannot guarantee that an
LLM will never produce an unsupported statement.

Built with **FastAPI**, **LangChain Google Gemini Embedding 2**, **Pinecone**, and **LangChain Groq**
using the configured model `qwen/qwen3.8-27b`.

## Demo Video

[Watch the Swagger UI recording showing the RAG API output (MP4)](https://github.com/Neel1705lad/AppMixo-ASSESSMENT/blob/main/Kubernetes%20Documentation%20RAG%20-%20Swagger%20UI%20-%20Google%20Chrome%202026-12-01%2012-38-30.mp4)

The video is stored with Git LFS. GitHub may offer it as a download rather than playing it inline
in the README.

---

## 1. Project Overview & Problem Statement

Large Language Models (LLMs) often hallucinate or cite outdated API specs when asked technical infrastructure questions. In production Kubernetes environments, incorrect manifests or hallucinated flags cause deployment outages.

This assessment project implements a structure-aware RAG pipeline that:
1. Scrapes and cleans official Kubernetes documentation URLs while respecting robots.txt, rate limits, and broken/duplicate links.
2. Preserves code text, including boundary whitespace, plus headings, tables, and callouts. A local
   comparison verified exact `<pre>` text for all 171 code blocks across the 11 cached successful pages.
3. Chunks documentation without crossing section boundaries and stores atomic code blocks.
4. Generates 3072-dimensional embeddings with Gemini Embedding 2 and stores deterministic chunk IDs in the configured Pinecone index and namespace.
5. Employs Groq LLM inference under strict grounding prompts, refusing unsupported queries and building citations strictly from verified retrieval metadata.
6. Exposes a FastAPI HTTP interface with consistent answer, refusal, and error response schemas.

---

## 2. Architecture Diagram

```mermaid
flowchart TD
    subgraph Ingestion Pipeline
        U[urls.txt] --> S[Scraper with Caching & robots.txt]
        S --> R[data/raw/*.html]
        R --> P[K8sDocParser div.td-content]
        P --> D[data/parsed/*.json]
        D --> C[StructureAwareChunker]
        C --> E[LangChain Google Gemini Embedding 2]
        E --> DB[(Pinecone Serverless Index)]
    end

    subgraph Runtime Q&A Pipeline
        Client([User / Client]) --> API[FastAPI POST /ask]
        API -->         Middleware[Request ID & Total Latency]
        Middleware --> Ret[DocumentRetriever + MIN_SCORE Threshold]
        Ret --> DB
        Ret -->|Numbered Excerpts| Gen[GroqGenerator ChatGroq configured Qwen model]
        Gen --> Val[Strict Evidence & Citation Validator]
        Val -->|Grounded Answer or Clean Refusal| API
    end
```

---

## 3. Complete Project Folder Structure

```text
AppMixo-ASSESSMENT/
├── src/
│   └── k8s_docs_qa/
│       ├── __init__.py
│       ├── api/
│       │   ├── __init__.py
│       │   ├── controllers/
│       │   │   ├── __init__.py
│       │   │   ├── ask_controller.py
│       │   │   └── health_controller.py
│       │   ├── routes/
│       │   │   ├── __init__.py
│       │   │   ├── ask.py
│       │   │   └── health.py
│       │   ├── services/
│       │   │   ├── __init__.py
│       │   │   └── api_service.py
│       │   └── middleware/
│       │       ├── __init__.py
│       │       └── request_id.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── config.py
│       │   ├── logging_config.py
│       │   ├── lifespan.py
│       │   └── exceptions.py
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── scraper.py
│       │   ├── parser.py
│       │   ├── chunker.py
│       │   └── ingestion_service.py
│       ├── embeddings/
│       │   ├── __init__.py
│       │   └── google_embedding_service.py
│       ├── vectorstore/
│       │   ├── __init__.py
│       │   └── pinecone_store.py
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── retriever.py
│       │   ├── generator.py
│       │   ├── rag_service.py
│       │   └── prompts/
│       │       ├── __init__.py
│       │       ├── system_prompt.md
│       │       └── refusal_prompt.md
│       ├── models/
│       │   ├── __init__.py
│       │   ├── document_model.py
│       │   ├── request_model.py
│       │   ├── response_model.py
│       │   └── error_model.py
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── url_utils.py
│       │   ├── fingerprint_utils.py
│       │   └── text_utils.py
│       └── cli.py
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── parsed/
│   │   └── .gitkeep
│   └── pinecone_manifest.json  # local page fingerprints and chunk IDs
│
├── eval/
│   └── questions.jsonl
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_url_utils.py
│   │   ├── test_scraper.py
│   │   ├── test_parser.py
│   │   ├── test_chunker.py
│   │   ├── test_embeddings.py
│   │   ├── test_vectorstore.py
│   │   ├── test_retriever.py
│   │   ├── test_generator.py
│   │   ├── test_rag_service.py
│   │   └── test_evaluate.py
│   ├── integration/
│   │   ├── test_ingestion_pipeline.py
│   │   └── test_api_integration.py
│   └── fixtures/
│       ├── sample_kubernetes.html
│       ├── sample_code.html
│       └── sample_table.html
│
├── scripts/
│   ├── scrape.py
│   ├── index.py
│   └── evaluate.py
│
├── docs/
│   ├── architecture.md
│   └── evaluation.md
│
├── main.py
├── urls.txt
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── Dockerfile
├── Makefile
├── README.md
├── INTERVIEW_NOTES.md
└── .github/
    └── workflows/
        └── ci.yml
```

---

## 4. Technology Stack & Trade-Offs

| Component | Choice | Reason for Selection | Trade-Off / Alternative Considered |
|---|---|---|---|
| **LLM Provider** | LangChain Groq (`qwen/qwen3.8-27b`, from `GROQ_MODEL`) | ChatGroq integration with structured output and temperature 0. | Depends on Groq API key, model availability, and network access. |
| **Embeddings** | LangChain Google GenAI (`gemini-embedding-2-preview`) | Managed 3072-dimensional embeddings with document titles and separate document/query task types. | Requires a Google AI Studio API key and network access. |
| **Vector store** | Pinecone serverless | Managed cosine-similarity search with a configured namespace; a local manifest supports incremental, idempotent replacement of page chunks. | Requires a Pinecone API key and a compatible serverless index. |
| **Framework** | LangChain (`langchain-core`) | Standardized document, vector store, and chat interfaces. | Avoided deprecated legacy chains (`RetrievalQA`) in favor of direct pipeline. |
| **Web Server** | FastAPI + Uvicorn | Async performance, automated OpenAPI / Swagger generation, Pydantic v2 validation. | Flask is synchronous; Django is too heavyweight. |

---

## 5. Prerequisites & Windows Setup

### Prerequisites
- Python 3.11+
- Git
- Windows PowerShell or Command Prompt

### Step 1: Clone Repository
```powershell
git clone https://github.com/Neel1705lad/AppMixo-ASSESSMENT.git
cd AppMixo-ASSESSMENT
```

### Step 2: Create Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```powershell
python -m pip install -e ".[dev]"
```

### Alternative: Set up with `uv`

Install `uv` if it is not already available, then sync the locked project dependencies and
development tools. `uv sync` creates the `.venv` environment from `uv.lock`.
```powershell
winget install --id astral-sh.uv -e
uv sync --extra dev
```

Use `uv run` to run project commands in that environment:
```powershell
uv run pytest tests\ -q
uv run uvicorn main:app --reload
```

### Step 4: Environment Configuration
Copy `.env.example` to `.env`:
```powershell
copy .env.example .env
```
Open `.env` and set your Groq, Google AI Studio, and Pinecone credentials:
```env
GROQ_API_KEY=gsk_your_real_groq_api_key_here
GOOGLE_API_KEY=your_google_ai_studio_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```
The application creates the configured Pinecone index when it does not exist. An existing index must use
the configured embedding dimension and cosine metric; the application does not delete or resize indexes.

---

## 6. Execution Instructions

### A. Scraping Documentation
Reads the 13 input lines in `urls.txt` (12 unique normalized URLs: 11 cached successful pages and
one intentionally broken 404 in the current local cache):
```powershell
python scripts/scrape.py
```
*Run again to observe 100% cache hits without redundant network requests:*
```powershell
python scripts/scrape.py
```
*To force conditional request re-validation:*
```powershell
python scripts/scrape.py --refresh
```

Raw HTML and its metadata are cached under `data/raw/` as `<sha1>.html` and `<sha1>.meta.json`.
Parsed structured JSON is written under `data/parsed/` by indexing. These generated files are local
and git-ignored; they are not shipped in the repository.

To try a different page, first confirm you are allowed to fetch it and that its site's `robots.txt`
permits this user agent. Add the URL as a new line in `urls.txt`, then run:

```powershell
python scripts/scrape.py
python scripts/index.py
python -m k8s_docs_qa.cli inspect "https://example.com/docs/page/"
```

`inspect` displays the parsed title, sections, lists, tables, notes, and code-block previews. The
full structured output is in the matching `data/parsed/<sha1>.json`; raw fetched HTML is in
`data/raw/<sha1>.html`. The parser is tuned for Kubernetes documentation and has generic `main`,
`article`, and `body` fallbacks, so unrelated sites may need parser-specific selectors and a manual
content-quality check. Only add trusted pages: any successfully parsed URL in `urls.txt` becomes
eligible for retrieval.

### B. Indexing Chunks into Pinecone
Parses HTML, applies structure-aware chunking, generates embeddings, and persists chunks:
```powershell
python scripts/index.py
```

The index uses the configured Pinecone index and namespace, Gemini Embedding 2 with 3072 dimensions,
and cosine similarity. Do not change the dimension or metric on an existing Pinecone index. The
manifest records per-page fingerprints locally; it does not replace Pinecone as the vector store.
The parser version was incremented to preserve the complete code-block text; after updating the
project, rerun indexing to refresh affected chunks in the existing namespace.
*Run again to observe idempotent indexing (0 duplicate chunks created):*
```powershell
python scripts/index.py
```

### C. Launching FastAPI API Server
Start the development server with live reload:
```powershell
uvicorn main:app --reload
```
Navigate to Swagger UI in your browser:
**`http://localhost:8000/docs`**

---

## 7. API Examples

### Successful Answer (`POST /ask`)
**Request:**
```json
{
  "question": "What is a Kubernetes Pod?",
  "top_k": 3
}
```
**Response (HTTP 200):**
```json
{
  "question": "What is a Kubernetes Pod?",
  "refused": false,
  "answer": "A Pod is the smallest deployable unit of computing in Kubernetes, representing a single instance of a running process. Pods contain one or more containers that share storage and network resources.",
  "refusal_reason": null,
  "sources": [
    {
      "url": "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/",
      "title": "Pods",
      "section": "Pods > What is a Pod?",
      "anchor_url": "https://v1-33.docs.kubernetes.io/docs/concepts/workloads/pods/#what-is-a-pod",
      "score": 0.78
    }
  ]
}
```

The sample score is illustrative (the value above is from the requested response example), not a
measured result for the current Pinecone index. At runtime, `score` is passed through from Pinecone's
cosine-similarity result. It is a retrieval similarity score, **not an answer-confidence probability**.

### Refused Unsupported Question (`POST /ask`)
**Request:**
```json
{
  "question": "How do you configure Kubernetes RBAC cluster roles?",
  "top_k": 5
}
```
**Response (HTTP 200):**
```json
{
  "question": "How do you configure Kubernetes RBAC cluster roles?",
  "refused": true,
  "answer": null,
  "refusal_reason": "no_relevant_content",
  "sources": []
}
```

### Error responses

The endpoint documents and returns these error contracts:

| HTTP | Code | Meaning |
|---|---|---|
| 422 | `INVALID_INPUT` | The question or `top_k` failed validation. |
| 500 | `INTERNAL_SERVER_ERROR` | Unexpected server failure; internal details are logged, not returned. |
| 502 | `LLM_GENERATION_FAILED` | Groq could not generate a structured answer. |
| 503 | `VECTOR_DATABASE_UNAVAILABLE` | Pinecone is unavailable, the index is uninitialized, or the namespace has no vectors. |

Error responses contain an `error` object with `code`, `message`, `request_id`, and nullable
`details`. The same request ID is returned in `X-Request-ID`; `X-Process-Time-Ms` reports total
request time. An empty index is an operational 503, not a successful out-of-scope refusal.

Pinecone, Groq, and unexpected errors return safe public messages and `details: null`; exception
details are logged server-side. Invalid request details include validation messages without echoing
the submitted question value. Leading/trailing whitespace is removed before retrieval; the
successful/refused response echoes the original submitted question.

Examples (the request IDs below are illustrative):

```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "Invalid question or top_k parameter.",
    "request_id": "d451ef37-ef3c-4dbc-9f8c-bb273847d314",
    "details": "Question must be at least 3 characters long after stripping whitespace."
  }
}
```

```json
{
  "error": {
    "code": "VECTOR_DATABASE_UNAVAILABLE",
    "message": "Pinecone is unavailable or the index is not initialized.",
    "request_id": "d451ef37-ef3c-4dbc-9f8c-bb273847d314",
    "details": null
  }
}
```

```json
{
  "error": {
    "code": "LLM_GENERATION_FAILED",
    "message": "Unable to generate an answer from the language model.",
    "request_id": "d451ef37-ef3c-4dbc-9f8c-bb273847d314",
    "details": null
  }
}
```

```json
{
  "error": {
    "code": "INTERNAL_SERVER_ERROR",
    "message": "An unexpected internal error occurred.",
    "request_id": "d451ef37-ef3c-4dbc-9f8c-bb273847d314",
    "details": null
  }
}
```

---

## 8. Evaluation Framework

The labeled dataset contains 32 questions (22 in-scope, 10 out-of-scope). Run retrieval-only
evaluation or the end-to-end evaluation:

```powershell
# Retrieval evaluation
python scripts/evaluate.py

# End-to-end evaluation including LLM generation and citation precision
python scripts/evaluate.py --end-to-end

# Threshold calibration sweep
python scripts/evaluate.py --sweep
```

The script reports Hit@K, MRR, section hits, retrieval accuracy (Hit@5), answer correctness
(a documented expected-fact token-overlap heuristic), citation precision/coverage, refusal counts,
and all failure cases. End-to-end evaluation calls the configured embedding service and Groq through
the configured Pinecone index and may incur provider usage.

### Results status

No live evaluation result is claimed here. Previously recorded values came from a different local
embedding/vector-store setup and do not represent the current Gemini/Pinecone configuration. Run the
following only after the current Pinecone namespace has been indexed and credentials are configured:

```powershell
python scripts/evaluate.py --end-to-end
```
The evaluation script prints all failures; do not treat the heuristic answer-correctness score as a
human or model-judged factuality assessment.

---

## 9. Running Tests & Quality Checks

```powershell
# Run all unit and integration tests
pytest tests/ -v

# Run linting
ruff check .

# Run static type checking
mypy src
```

---

## 10. Docker Deployment

Build and run using Docker:
```bash
docker build -t k8s-docs-rag:latest .
docker run -p 8000:8000 `
  -e GROQ_API_KEY="your_groq_api_key" `
  -e GOOGLE_API_KEY="your_google_api_key" `
  -e PINECONE_API_KEY="your_pinecone_api_key" `
  -v k8s_data:/app/data k8s-docs-rag:latest
```

---

## 11. Known Limitations & Future Improvements
1. **Scope:** The input contains 12 unique normalized URLs, including one known broken URL; the current local cache contains 11 successful pages. Expand `urls.txt` deliberately and inspect parsed output before indexing.
2. **Hybrid Search:** Currently relies on dense Gemini embeddings. Adding sparse keyword retrieval would enhance exact-match recall for command flags.
3. **Re-ranking:** Introducing a cross-encoder re-ranker (e.g. `bge-reranker-base`) would further improve top-1 excerpt precision.
4. **Readiness:** This is an assessment/development service, not a production certification. Live Pinecone/Groq behavior and quality metrics must be validated in the deployment environment; configure authentication, monitoring, rate limits, and operational alerting before public deployment.

## 12. AI Tools and Assistance

GitHub Copilot in VS Code assisted with implementation review, documentation updates, regression-test
writing, and preparation of the QA report. Suggestions were checked against the repository and
validated with the offline test suite. Live provider evaluation results are not claimed unless
generated by running the documented evaluation command with the configured services.

---

## 13. Troubleshooting & FAQ
- **422 `INVALID_INPUT`:** The question must be 3–1000 characters after trimming; `top_k` must be an integer from 1 to 10.
- **503 `VECTOR_DATABASE_UNAVAILABLE`:** Check Pinecone credentials/index/namespace. If the namespace is empty, run `python scripts/index.py`.
- **502 `LLM_GENERATION_FAILED`:** Check the configured `GROQ_MODEL`, `GROQ_API_KEY`, and network access to Groq.
