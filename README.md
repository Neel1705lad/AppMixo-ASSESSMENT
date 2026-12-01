# Kubernetes Documentation RAG Application

An enterprise-grade, strictly grounded Retrieval-Augmented Generation (RAG) service answering Kubernetes inquiries strictly from official documentation without hallucination.

Built with **FastAPI**, **LangChain Google Gemini Embedding 2**, **Pinecone**, and **LangChain Groq (Qwen3-32B)**.

---

## 1. Project Overview & Problem Statement

Large Language Models (LLMs) often hallucinate or cite outdated API specs when asked technical infrastructure questions. In production Kubernetes environments, incorrect manifests or hallucinated flags cause deployment outages.

This project implements a production-ready, structure-aware RAG pipeline that:
1. Scrapes and cleans official Kubernetes documentation URLs while respecting robots.txt, rate limits, and broken/duplicate links.
2. Preserves complex code examples, indentation, headings, tables, and callouts.
3. Chunks documentation without crossing section boundaries and stores atomic code blocks.
4. Generates 3072-dimensional embeddings with Gemini Embedding 2 and stores deterministic chunk IDs in Pinecone.
5. Employs Groq LLM inference under strict grounding prompts, refusing unsupported queries and building citations strictly from verified retrieval metadata.
6. Exposes a robust FastAPI HTTP interface conforming to a strict error contract.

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
        API --> Middleware[RequestId & Latency Middleware]
        Middleware --> Ret[DocumentRetriever + MIN_SCORE Threshold]
        Ret --> DB
        Ret -->|Numbered Excerpts| Gen[GroqGenerator ChatGroq qwen3-32b]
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
│   │   └── test_rag_service.py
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
| **LLM Provider** | LangChain Groq (`qwen/qwen3.8-27b`) | ChatGroq integration with structured output and temperature 0. | Depends on Groq API key and network access. |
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
pip install -r requirements.txt -r requirements-dev.txt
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
Downloads and caches the 13 Kubernetes documentation URLs from `urls.txt`:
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

### B. Indexing Chunks into Pinecone
Parses HTML, applies structure-aware chunking, generates embeddings, and persists chunks:
```powershell
python scripts/index.py
```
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
      "score": 0.8924
    }
  ]
}
```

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

---

## 8. Evaluation Framework

Run the benchmark evaluation across all 32 ground-truth questions in `eval/questions.jsonl`:

```powershell
# Retrieval evaluation
python scripts/evaluate.py

# End-to-end evaluation including LLM generation and citation precision
python scripts/evaluate.py --end-to-end

# Threshold calibration sweep
python scripts/evaluate.py --sweep
```

### Actual Benchmark Results
Results from an earlier local-embedding configuration are not comparable to the current Gemini/Pinecone
configuration. Re-run the evaluation against the current index before reporting metrics:
```powershell
python scripts/evaluate.py --end-to-end
```
This requires a populated Pinecone namespace and valid Google and Groq credentials. The script prints
retrieval metrics, refusal results, and individual failures.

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
1. **Scope:** Limited to the 12 active Kubernetes URLs specified in the assessment. Expanding to the full documentation requires distributed crawling.
2. **Hybrid Search:** Currently relies on dense Gemini embeddings. Adding sparse keyword retrieval would enhance exact-match recall for command flags.
3. **Re-ranking:** Introducing a cross-encoder re-ranker (e.g. `bge-reranker-base`) would further improve top-1 excerpt precision.

---

## 12. Troubleshooting & FAQ
- **422 Unprocessable Entity:** Question must be at least 3 characters and top_k between 1 and 10.
- **503 Index Empty:** Run `python scripts/index.py` before querying `/ask`.
- **502 LLM Unavailable:** Check `GROQ_API_KEY` in your `.env` file and verify internet access to Groq's API.
