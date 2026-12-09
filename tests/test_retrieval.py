from pathlib import Path
from app.ingestion.chunker import TextChunk
from app.retrieval.embeddings import LocalHashEmbeddingProvider
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_store import SQLiteVectorStore


def test_hybrid_retriever_ranks_relevant_chunk_first(tmp_path: Path):
    db_path = tmp_path / "test.db"
    store = SQLiteVectorStore(db_path)
    embedder = LocalHashEmbeddingProvider()

    chunks = [
        TextChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="handbook.md",
            chunk_index=0,
            page=None,
            text="Rollback SLA is 5 minutes when canary error rate exceeds 1 percent.",
        ),
        TextChunk(
            chunk_id="c2",
            doc_id="d1",
            filename="handbook.md",
            chunk_index=1,
            page=None,
            text="Office lunch is served at 12:30 PM in the cafeteria.",
        ),
    ]
    embs = embedder.embed_texts([c.text for c in chunks])
    store.add_document("d1", "handbook.md", "md", chunks, embs)

    retriever = HybridRetriever(store=store, embedder=embedder)
    results = retriever.retrieve("What is the rollback SLA?", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].rrf_score > results[1].rrf_score
