# DocChat

A lightweight document Q&A service built with FastAPI, hybrid retrieval (dense embeddings + BM25), and a three-pane web interface with inline source citations.

## Setup

### Local (Python 3.12)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: configure an LLM/embedding provider key (runs locally without a key if omitted)
cp .env.example .env

uvicorn app.main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000), upload `.pdf`, `.md`, `.txt`, `.csv`, or `.json` files (or click **Sync Workspace** to index the bundled documents in `knowledge_base/`), and start asking questions.

### Docker

```bash
docker compose up --build
```

### Tests

```bash
pytest -v
```

## Architecture

```
Web UI (Document Library | Chat + Citations | Source Inspector)
   │
   ├── POST /api/documents ──► Parser (PDF/MD/TXT/CSV/JSON)
   │                              └─► Recursive Chunker (800 chars, 150 overlap)
   │                                     └─► Embeddings ─► SQLite (rag.db)
   │
   └── POST /api/chat ──► Query Guardrails (injection check)
                             └─► Hybrid Retriever (Cosine + BM25 -> RRF)
                                    └─► Confidence Gate (refuse weak matches)
                                           └─► Token-Budgeted Context ─► LLM
```

The backend is split into four focused packages:
- `app/ingestion/` — file parsing and boundary-aware chunking with page metadata preserved.
- `app/retrieval/` — embedding providers, SQLite + NumPy vector storage, Okapi BM25 scoring, and Reciprocal Rank Fusion.
- `app/llm/` — provider wrappers, prompt/context packing, and input/confidence guardrails.
- `app/observability/` — structured JSON logging with `request_id` correlation and in-memory query/latency metrics.

## RAG & Engineering Decisions

### Chunking
Documents are split recursively along paragraph, line, and sentence boundaries (`chunk_size=800`, `chunk_overlap=150`). Fixed character slicing is simpler, but it cuts mid-sentence and makes retrieved snippets harder to read in the citation inspector. Overlap keeps context intact when an answer spans a boundary.

### Vector Store & Embeddings
I considered running Qdrant or ChromaDB as a separate service, but went with SQLite + NumPy `float32` blobs (`app/retrieval/vector_store.py`). For small-to-medium document sets (up to ~50k chunks), exact cosine similarity in NumPy takes a few milliseconds and avoids extra infrastructure or heavy C++ build dependencies. The storage layer is isolated behind a small class so swapping in `pgvector` or Qdrant later is straightforward.

For embeddings, `EmbeddingProvider` supports OpenAI (`text-embedding-3-small`), Gemini (`gemini-embedding-001`), Ollama (`nomic-embed-text`), and a deterministic local feature-hashing fallback (`LocalHashEmbeddingProvider`) so the service can still be run and tested offline without API keys.

### Retrieval
Pure vector search often misses exact identifiers like error codes, version numbers (`v2.18.0`), or incident IDs, while pure keyword search misses synonyms. Combining dense cosine similarity and Okapi BM25 via Reciprocal Rank Fusion (`rrf_k=60`) gives both signals without having to tune fragile score-normalization weights.

### LLM & Orchestration
Rather than pulling in LangChain or LlamaIndex, the pipeline is written directly in Python using `httpx`. The entire retrieval-to-prompt flow is ~150 lines, which makes token budgeting, error handling, and latency tracking explicit and easy to debug. `LLMProvider` supports OpenAI (`gpt-4o-mini`), Gemini (`gemini-3.5-flash-lite`), Ollama (`llama3.2`), and `LocalExtractiveProvider` (sentence-overlap extraction with citations when no key is configured).

### Prompt & Context Management
`build_context()` packs retrieved chunks as numbered blocks (`[1] Source: filename, p. X`) up to `MAX_CONTEXT_TOKENS` (default `3000`) so large uploads never blow past the model's context window. Chat history is capped at the last 4 turns. The system prompt instructs the model to answer only from the supplied excerpts, cite inline using `[1]`, `[2]`, and refuse when evidence is missing.

### Guardrails & Quality Controls
- **Confidence Gate:** Before calling the LLM, `has_sufficient_evidence()` checks that the top RRF score meets `MIN_RELEVANCE_SCORE` and has either lexical overlap or meaningful vector similarity. Out-of-scope queries short-circuit with a refusal instead of hallucinating.
- **Input Validation & Injection Checks:** Uploads are restricted by extension and size (15 MB), queries are length-capped, and `inspect_query()` flags common prompt-injection phrases in telemetry.
- **Automated Tests:** `tests/` covers chunking/page preservation, hybrid RRF ranking, guardrail checks, and end-to-end API behavior (`/api/documents`, `/api/chat`, refusals, `/api/metrics`).

### Observability
Every HTTP request gets a `request_id` (`X-Request-ID`) propagated into single-line JSON logs. Each `/api/chat` response returns `retrieval_ms`, `llm_ms`, `total_ms`, `context_tokens_est`, `grounded` status, and any `guardrail_flags`, which are also aggregated at `/api/metrics`.

## Productionizing on a Hyperscaler (AWS / GCP / Azure / Cloudflare)

Moving this from a single-container setup to a scalable production deployment would require:

1. **Managed Vector & Object Storage:** Replace SQLite with `pgvector` (RDS / Cloud SQL) or Qdrant/OpenSearch for HNSW indexing and per-tenant metadata filtering, and store raw uploaded files in S3 / GCS / R2.
2. **Asynchronous Ingestion:** Decouple file uploads from parsing and embedding using a queue (SQS / Pub/Sub / Cloudflare Queues) and worker processes so large PDFs don't block API workers. Add OCR (Textract / Document AI) for scanned PDFs.
3. **Caching & Streaming:** Cache query embeddings and frequent answers in Redis, and stream LLM responses over Server-Sent Events (SSE) to improve time-to-first-token.
4. **Auth & Isolation:** Add OIDC/JWT authentication, enforce tenant/document ACLs inside vector queries, and store provider keys in Secrets Manager / KMS with API gateway rate limiting.
5. **Tracing & Continuous Evals:** Export OpenTelemetry traces to Cloud Trace / Datadog and run automated retrieval/faithfulness evals (e.g., Recall@5, citation precision) in CI before deploying prompt or chunking changes.

## Engineering Standards Followed & Skipped

- **Followed:** Clear module boundaries, typed Pydantic schemas, structured JSON logging, unit + API integration tests, and reproducible Docker packaging with a healthcheck.
- **Skipped (for simplicity):** Token-by-token SSE streaming (returning full JSON keeps citation binding straightforward), cross-encoder reranking, multi-user auth, and OCR for image-based PDFs.

## AI-Assisted Development Approach

I used an AI coding assistant to speed up repetitive scaffolding—FastAPI route boilerplate, CSS layout, and pytest fixtures—while keeping architecture boundaries, retrieval math, and trade-off decisions under manual control.

- **Keeping code maintainable:** Every module was kept small and single-purpose, dependencies were kept minimal (plain `httpx` over heavy SDKs/frameworks), and every endpoint and guardrail was verified with `pytest` after edits.
- **Do's:** Use AI for boilerplate, test scaffolding, and rubber-ducking edge cases; always read and simplify generated code.
- **Don'ts:** Don't accept unverified abstractions or bloated dependency trees, and don't let generated docs speak for your own design choices.

## What I'd Add Next

1. **Evaluation Dataset:** A golden Q&A set to measure Recall@5, citation accuracy, and refusal rate automatically in CI.
2. **Streaming + PDF Highlighting:** SSE token streaming paired with a PDF viewer that highlights the exact cited passage.
3. **Cross-Encoder Reranking:** Rerank the top-20 RRF candidates with a lightweight cross-encoder before packing the top-5 into the LLM prompt.
