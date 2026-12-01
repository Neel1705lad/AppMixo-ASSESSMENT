# Interview Preparation & Architecture Notes

This guide prepares the candidate for the 25–30 minute technical interview for the AI Engineer assessment at AppMixo.

---

## Part A: Application Architecture in 10 Steps

1. **URL Normalization & Deduplication:** URLs in `urls.txt` are normalized (fragments removed, trailing slashes standardized, scheme/netloc lowercased) and deduplicated preserving order.
2. **Polite Web Scraping:** `Scraper` inspects `robots.txt`, enforces a 1.5s crawl delay per host, and downloads raw HTML into `data/raw/` with SHA-1 cache hashing. Broken URLs (404) are cached to avoid re-requesting.
3. **Structured HTML Cleaning:** `K8sDocParser` isolates `div.td-content`, decomposes navigation, sidebars, and widgets, and parses headings (H1–H6), paragraphs, lists, tables, and notes.
4. **Code Block Preservation:** `pre.get_text()` extracts code without whitespace collapse or indentation distortion, keeping language metadata intact even when nested in lists.
5. **Structure-Aware Chunking:** `StructureAwareChunker` ensures chunks **never cross heading boundaries** and keeps code blocks **atomic**, producing LangChain `Document` objects with complete metadata.
6. **Gemini Embeddings:** `GoogleEmbeddingService` uses LangChain's `GoogleGenerativeAIEmbeddings` with `gemini-embedding-2-preview` and 3072-dimensional vectors.
7. **Pinecone Storage:** Chunks are saved in a Pinecone serverless index under a configured namespace, using deterministic IDs (`{page_id}#{chunk_index:04d}`). A local manifest stores fingerprints for incremental indexing.
8. **Similarity Filtering & Thresholding:** `DocumentRetriever` queries Pinecone using cosine similarity and filters results against `MIN_SCORE` (0.70).
9. **Grounded Groq Generation:** Numbered surviving excerpts are injected into a strict system prompt; LangChain `ChatGroq` (`qwen/qwen3.8-27b`) generates structured responses (`LLMAnswer`).
10. **Strict Evidence & Source Verification:** The service verifies that cited excerpt IDs match retrieved candidates, builds citations strictly from retrieved metadata, or triggers a clean refusal.

---

## Part B: 30 Technical Questions & Answers

### 1. What is RAG?
Retrieval-Augmented Generation enhances LLMs by retrieving relevant domain-specific document chunks at query time and injecting them into the prompt context, grounding the LLM's response in verifiable facts.

### 2. Why LangChain?
LangChain provides standardized, reusable interfaces for documents (`Document`), embeddings (`Embeddings`), and vector stores, avoiding vendor lock-in. We specifically avoid legacy deprecated chains like `RetrievalQA` in favor of explicit modular services.

### 3. Why Groq?
Groq’s Language Processing Units (LPUs) provide near-instantaneous token generation (200–300+ tokens/sec) with temperature 0 stability, making real-time RAG interactive and low-latency.

### 4. Why Gemini Embedding 2?
The project uses LangChain's Google GenAI integration with Gemini Embedding 2 for managed semantic embeddings. It avoids local PyTorch/Sentence Transformers runtime dependencies, but requires a Google API key and network access.

### 5. Why Pinecone?
Pinecone provides managed cosine-similarity search without requiring a local native vector database. Page fingerprints and deterministic chunk IDs make indexing repeatable; the local manifest is only bookkeeping, while vectors and content live in Pinecone.

### 6. Why 3072 Dimensions?
The embedding service validates every document and query vector against the configured 3072 dimensions. Pinecone index creation and connection validation use the same setting, preventing incompatible vectors from reaching the database.

### 7. What is cosine similarity?
Cosine similarity measures the cosine of the angle between two multi-dimensional vectors:
$$\text{Cosine Similarity} = \frac{A \cdot B}{\|A\| \|B\|}$$
It evaluates directional alignment rather than magnitude. Pinecone returns cosine similarity scores for the configured index, which the retriever compares directly with `MIN_SCORE`.

### 8. What is chunking?
Chunking is the process of splitting long documents into smaller, cohesive passages that fit within vector store context windows and maximize retrieval precision.

### 9. Why structure-aware chunking?
Naïve text splitters split text indiscriminately across token counts, chopping code blocks in half or mixing unrelated sections. Structure-aware chunking respects HTML heading hierarchies and keeps atomic elements intact.

### 10. How do you preserve code examples?
By extracting text directly from `<pre>` tags using `pre.get_text()`, stripping only surrounding empty lines, preserving exact spaces, indentation, and newlines, and forbidding generic whitespace normalizers.

### 11. How do you handle duplicate URLs?
URLs are normalized (removing fragments and standardizing trailing slashes) and deduplicated using an ordered set, tracking skipped duplicates in the scraping report.

### 12. How do you handle broken URLs?
Broken links (e.g. HTTP 404) are caught during scraping, logged in the scrape report, and their 404 status is cached locally so repeated runs do not re-request dead endpoints.

### 13. How does robots.txt work?
The scraper reads the host's `/robots.txt` using `urllib.robotparser`, checks permission for our User-Agent before making page requests, and respects any `Crawl-delay`.

### 14. How does incremental indexing work?
Each page's structured content, parser version, chunker version, and embedding model are hashed into a SHA-256 fingerprint. If the fingerprint matches the stored manifest, the page is skipped.

### 15. How do deterministic IDs work?
Chunk IDs are constructed as `{page_id}#{chunk_index:04d}`, where `page_id = sha1(normalized_url)[:12]`. This guarantees reproducible IDs across runs without relying on random UUIDs.

### 16. What happens when a page changes?
The new chunks are generated and upserted into Pinecone first. Afterward, any previous chunk IDs for that page that are no longer present are deleted from the namespace.

### 17. How does retrieval work?
The query is embedded with `GoogleEmbeddingService`; Pinecone returns the top K nearest chunks by cosine similarity. Results are filtered by `MIN_SCORE`.

### 18. What is top_k?
`top_k` specifies the maximum number of nearest document chunks returned by the vector store for a given query (default: 5).

### 19. How is MIN_SCORE calibrated?
By running a threshold sweep script (`scripts/evaluate.py --sweep`) from 0.50 to 0.85 across ground-truth questions to identify the score that maximizes recall on in-scope questions while refusing out-of-scope queries.

### 20. How do you prevent hallucinations?
Through three layers of defense: (1) System prompt instructing the model to rely exclusively on excerpts, (2) Temperature 0 for deterministic greedy decoding, and (3) Post-generation validation of excerpt IDs.

### 21. How does refusal work?
If no chunks exceed `MIN_SCORE`, if the LLM marks the query unanswerable, or if evidence IDs are invalid, the API returns a structured refusal (`refused: true`) with a specific refusal reason.

### 22. How are sources generated?
Never from LLM hallucinated URLs. Citations are built strictly from the metadata of retrieved chunks that were actually cited in the LLM's `used` array.

### 23. How do you validate citations?
The service checks that every integer in the LLM's `used` field corresponds to an excerpt actually retrieved and passed in the context for that specific request.

### 24. How do you handle Groq failures?
Using Tenacity retries with exponential backoff on 429/5xx responses. If retries are exhausted, the service raises `LLMError`, which maps to an HTTP 502 response.

### 25. How do you handle Pinecone failures?
Database exceptions are caught and wrapped in `StoreError`, which maps cleanly to HTTP 503 without exposing internal tracebacks.

### 26. How do you measure retrieval quality?
Using Hit@K (1, 3, 5), Mean Reciprocal Rank (MRR), and Section Hit Rate across labeled evaluation queries in `eval/questions.jsonl`.

### 27. What is MRR?
Mean Reciprocal Rank calculates the average of the reciprocal ranks of the first relevant document retrieved across all queries. A perfect ranking yields 1.0.

### 28. How would you scale the application?
By adding Redis caching for repeated query embeddings, tuning Pinecone serverless scaling, and deploying FastAPI across Kubernetes worker pods with horizontal pod autoscaling.

### 29. What are the limitations?
The current index covers a fixed set of 12 documentation URLs. Dense embedding search alone can occasionally miss exact keyword acronyms compared to hybrid BM25 search.

### 30. How would you improve the project?
Implement hybrid retrieval (BM25 + dense vectors), add a cross-encoder re-ranker (`bge-reranker-base`), and support streaming responses via Server-Sent Events (SSE).

---

## Part C: Live Coding Modification Guide

| Task | Target File | Line / Config Setting to Change |
|---|---|---|
| **Change chunk size** | `.env` or `src/k8s_docs_qa/core/config.py` | Change `CHUNK_SIZE=1400` to desired character size. |
| **Change top_k** | `.env` or `src/k8s_docs_qa/core/config.py` | Change `TOP_K=5` (or pass `top_k` in `/ask` request payload). |
| **Change similarity threshold** | `.env` or `src/k8s_docs_qa/core/config.py` | Change `MIN_SCORE=0.70`. |
| **Change Groq model** | `.env` or `src/k8s_docs_qa/core/config.py` | Change `GROQ_MODEL=qwen/qwen3.8-27b` to a model available for your Groq account. |
| **Change system prompt** | `src/k8s_docs_qa/rag/prompts/system_prompt.md` | Edit markdown instructions and grounding constraints. |
| **Add documentation URL** | `urls.txt` | Append URL to new line, then re-run `scrape.py` and `index.py`. |
| **Change embedding model** | `.env` or `src/k8s_docs_qa/core/config.py` | Change `GOOGLE_EMBEDDING_MODEL` to a compatible Google embedding model. |
| **Change vector database** | `src/k8s_docs_qa/vectorstore/pinecone_store.py` | Replace Pinecone operations and the page manifest integration. |
| **Add a response field** | `src/k8s_docs_qa/models/response_model.py` | Add field to `AskResponse` (e.g. `latency_ms: float`). |
| **Add new API endpoint** | `src/k8s_docs_qa/api/routes/` & `main.py` | Define router endpoint function and include in `main.py`. |
| **Add evaluation metric** | `scripts/evaluate.py` | Add metric field to `EvalMetrics` and calculate in loop. |
| **Add a new error code** | `src/k8s_docs_qa/core/exceptions.py` & `main.py` | Define custom exception and register `@app.exception_handler`. |

---

## Part D: Five-Minute Live Demonstration Script

1. **Show Directory Structure:**
   - Display `src/k8s_docs_qa` modular layout.
2. **Show `urls.txt`:**
   - Highlight the 13 URLs, including duplicate variation, fragment URL, and broken 404 URL.
3. **Run Scraper:**
   ```powershell
   python scripts/scrape.py
   ```
   - Show downloads and caching.
4. **Demonstrate Cache Hits:**
   ```powershell
   python scripts/scrape.py
   ```
   - Show 0 page network requests and 100% cache hits.
5. **Run Indexing:**
   ```powershell
   python scripts/index.py
   ```
   - Show structured chunk generation and Pinecone persistence.
6. **Demonstrate Idempotency:**
   ```powershell
   python scripts/index.py
   ```
   - Show 0 duplicate chunks created.
7. **Open Swagger UI:**
   ```powershell
   uvicorn main:app --reload
   ```
   - Open `http://localhost:8000/docs`.
8. **Ask In-Scope Question:**
   - Post `{"question": "What is a Kubernetes Pod?", "top_k": 3}`.
   - Show grounded answer and verified source deep-link.
9. **Ask Out-of-Scope Question:**
   - Post `{"question": "How do you configure RBAC ClusterRoles in Kubernetes?"}`.
   - Show clean refusal response (`refused: true`, `no_relevant_content`).
10. **Run Evaluation Benchmark:**
    ```powershell
    python scripts/evaluate.py
    ```
    - Show Hit@K, MRR, and refusal metrics across the labeled questions.
11. **Show Passing Tests:**
    ```powershell
    pytest tests/ -v
    ```
