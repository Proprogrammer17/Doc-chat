import logging
import time
import uuid
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.ingestion.chunker import chunk_sections
from app.ingestion.parser import UnsupportedFileError, parse_document
from app.llm.guardrails import has_sufficient_evidence, inspect_query
from app.llm.prompt import build_context
from app.llm.providers import create_llm_provider
from app.logging_config import log_event, request_id_ctx, setup_logging
from app.models import (
    ChatRequest,
    ChatResponse,
    Citation,
    DocumentInfo,
    MetricsSnapshot,
    TelemetryInfo,
    UploadResponse,
)
from app.observability.metrics import MetricsCollector
from app.retrieval.embeddings import create_embedding_provider
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_store import SQLiteVectorStore

setup_logging(settings.log_level)
logger = logging.getLogger("docchat.api")

app = FastAPI(title="DocChat RAG", version="1.0.0")

store = SQLiteVectorStore(settings.db_path)
embedder = create_embedding_provider(settings)
llm_provider = create_llm_provider(settings)
retriever = HybridRetriever(store=store, embedder=embedder)
metrics = MetricsCollector()


def _reconcile_embeddings_if_needed() -> None:
    """Re-embed stored chunks automatically when switching embedding providers."""
    stored_provider = store.get_meta("embedding_provider")
    chunks = store.get_chunks()
    if chunks and stored_provider != embedder.name:
        try:
            new_embeddings = embedder.embed_texts([c.text for c in chunks])
            store.update_embeddings([c.chunk_id for c in chunks], new_embeddings)
            store.set_meta("embedding_provider", embedder.name)
            log_event(
                logger,
                logging.INFO,
                "embeddings_reconciled",
                provider=embedder.name,
                chunk_count=len(chunks),
            )
        except Exception as exc:
            log_event(logger, logging.WARNING, "embeddings_reconcile_failed", error=str(exc))
    elif stored_provider != embedder.name:
        store.set_meta("embedding_provider", embedder.name)


_reconcile_embeddings_if_needed()

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = request_id_ctx.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        request_id_ctx.reset(token)


def _ingest_bytes(filename: str, content: bytes) -> DocumentInfo:
    if len(content) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {settings.max_file_size_mb} MB.",
        )

    try:
        sections = parse_document(filename, content)
    except UnsupportedFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc

    if not sections:
        raise HTTPException(status_code=400, detail="Document contains no extractable text.")

    doc_id = uuid.uuid4().hex[:12]
    chunks = chunk_sections(
        sections=sections,
        doc_id=doc_id,
        filename=filename,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced zero chunks.")

    embeddings = embedder.embed_texts([c.text for c in chunks])
    file_type = Path(filename).suffix.lower().lstrip(".")
    doc_info = store.add_document(
        doc_id=doc_id,
        filename=filename,
        file_type=file_type,
        chunks=chunks,
        embeddings=embeddings,
    )
    log_event(
        logger,
        logging.INFO,
        "document_ingested",
        doc_id=doc_id,
        filename=filename,
        chunk_count=doc_info.chunk_count,
        char_count=doc_info.char_count,
    )
    return doc_info


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "llm_provider": llm_provider.name,
        "embedding_provider": embedder.name,
    }


@app.get("/api/metrics", response_model=MetricsSnapshot)
def get_metrics() -> MetricsSnapshot:
    doc_count, chunk_count = store.counts()
    snap = metrics.snapshot()
    return MetricsSnapshot(
        document_count=doc_count,
        chunk_count=chunk_count,
        total_queries=int(snap["total_queries"]),
        refusal_count=int(snap["refusal_count"]),
        guardrail_triggers=int(snap["guardrail_triggers"]),
        avg_retrieval_ms=float(snap["avg_retrieval_ms"]),
        avg_llm_ms=float(snap["avg_llm_ms"]),
        avg_total_ms=float(snap["avg_total_ms"]),
        active_llm_provider=llm_provider.name,
        active_embedding_provider=embedder.name,
    )


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    return store.list_documents()


@app.post("/api/documents", response_model=UploadResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    content = await file.read()
    doc_info = _ingest_bytes(file.filename, content)
    return UploadResponse(
        document=doc_info,
        message=f"Indexed '{doc_info.filename}' into {doc_info.chunk_count} chunks.",
    )


@app.post("/api/documents/sync-workspace", response_model=list[DocumentInfo])
def sync_workspace_documents() -> list[DocumentInfo]:
    if not KNOWLEDGE_BASE_DIR.exists():
        raise HTTPException(status_code=404, detail="Workspace knowledge base directory not found.")

    existing_names = {d.filename for d in store.list_documents()}
    loaded: list[DocumentInfo] = []
    for path in sorted(KNOWLEDGE_BASE_DIR.iterdir()):
        if path.is_file() and path.name not in existing_names:
            loaded.append(_ingest_bytes(path.name, path.read_bytes()))
    return loaded


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, str]:
    deleted = store.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    log_event(logger, logging.INFO, "document_deleted", doc_id=doc_id)
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    t_start = time.perf_counter()
    req_id = request_id_ctx.get()
    guardrail_flags = inspect_query(req.query)

    t_ret_start = time.perf_counter()
    top_k = req.top_k or settings.top_k
    try:
        retrieved = retriever.retrieve(query=req.query, top_k=top_k, doc_ids=req.doc_ids)
    except Exception as exc:
        log_event(logger, logging.ERROR, "retrieval_failed", error=str(exc))
        raise HTTPException(status_code=502, detail=f"Embedding/retrieval error: {exc}") from exc
    retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

    if not has_sufficient_evidence(retrieved, min_rrf_score=settings.min_relevance_score):
        total_ms = (time.perf_counter() - t_start) * 1000.0
        guardrail_flags.append("low_retrieval_confidence")
        metrics.record_query(
            retrieval_ms=retrieval_ms,
            llm_ms=0.0,
            total_ms=total_ms,
            grounded=False,
            guardrail_flags=guardrail_flags,
        )
        log_event(
            logger,
            logging.INFO,
            "chat_refused_low_confidence",
            retrieval_ms=round(retrieval_ms, 2),
            total_ms=round(total_ms, 2),
            flags=guardrail_flags,
        )
        return ChatResponse(
            answer=(
                "I couldn't find enough relevant information in the uploaded documents "
                "to answer that reliably. Try uploading a document covering this topic or "
                "rephrasing your question."
            ),
            citations=[],
            telemetry=TelemetryInfo(
                request_id=req_id,
                llm_provider=llm_provider.name,
                embedding_provider=embedder.name,
                retrieval_ms=round(retrieval_ms, 2),
                llm_ms=0.0,
                total_ms=round(total_ms, 2),
                chunks_retrieved=len(retrieved),
                context_tokens_est=0,
                grounded=False,
                guardrail_flags=guardrail_flags,
            ),
        )

    context_text, included, context_tokens = build_context(
        retrieved, max_tokens=settings.max_context_tokens
    )

    t_llm_start = time.perf_counter()
    try:
        answer = llm_provider.generate(
            query=req.query,
            context=context_text,
            retrieved=included,
            history=req.history,
        )
    except Exception as exc:
        log_event(logger, logging.ERROR, "llm_generation_failed", error=str(exc))
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc
    llm_ms = (time.perf_counter() - t_llm_start) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0

    citations = [
        Citation(
            index=idx,
            chunk_id=item.chunk.chunk_id,
            doc_id=item.chunk.doc_id,
            filename=item.chunk.filename,
            page=item.chunk.page,
            chunk_index=item.chunk.chunk_index,
            score=round(item.rrf_score, 4),
            vector_score=round(item.vector_score, 4),
            bm25_score=round(item.bm25_score, 4),
            text=item.chunk.text,
        )
        for idx, item in enumerate(included, start=1)
    ]

    metrics.record_query(
        retrieval_ms=retrieval_ms,
        llm_ms=llm_ms,
        total_ms=total_ms,
        grounded=True,
        guardrail_flags=guardrail_flags,
    )
    log_event(
        logger,
        logging.INFO,
        "chat_completed",
        retrieval_ms=round(retrieval_ms, 2),
        llm_ms=round(llm_ms, 2),
        total_ms=round(total_ms, 2),
        chunks_used=len(citations),
        context_tokens_est=context_tokens,
        flags=guardrail_flags,
    )

    return ChatResponse(
        answer=answer,
        citations=citations,
        telemetry=TelemetryInfo(
            request_id=req_id,
            llm_provider=llm_provider.name,
            embedding_provider=embedder.name,
            retrieval_ms=round(retrieval_ms, 2),
            llm_ms=round(llm_ms, 2),
            total_ms=round(total_ms, 2),
            chunks_retrieved=len(citations),
            context_tokens_est=context_tokens,
            grounded=True,
            guardrail_flags=guardrail_flags,
        ),
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
