from dataclasses import dataclass
import numpy as np
from app.retrieval.bm25 import BM25Scorer
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.vector_store import SQLiteVectorStore, StoredChunk


@dataclass
class RetrievedChunk:
    chunk: StoredChunk
    rrf_score: float
    vector_score: float
    bm25_score: float


class HybridRetriever:
    """
    Combines dense cosine similarity and BM25 lexical matching using
    Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        store: SQLiteVectorStore,
        embedder: EmbeddingProvider,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        chunks = self.store.get_chunks(doc_ids=doc_ids)
        if not chunks:
            return []

        q_vec = np.asarray(self.embedder.embed_texts([query])[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))

        vector_scores: list[float] = []
        for c in chunks:
            if c.embedding.shape[0] != q_vec.shape[0] or q_norm == 0:
                vector_scores.append(0.0)
                continue
            c_norm = float(np.linalg.norm(c.embedding))
            sim = float(np.dot(q_vec, c.embedding) / (q_norm * c_norm)) if c_norm > 0 else 0.0
            vector_scores.append(max(0.0, sim))

        bm25 = BM25Scorer([c.text for c in chunks])
        bm25_scores = bm25.score_all(query)

        vec_order = sorted(range(len(chunks)), key=lambda i: vector_scores[i], reverse=True)
        bm25_order = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)

        vec_rank = {idx: rank + 1 for rank, idx in enumerate(vec_order)}
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}

        results: list[RetrievedChunk] = []
        for idx, chunk in enumerate(chunks):
            # Only reward ranks where the signal actually matched > 0
            rrf = 0.0
            if vector_scores[idx] > 0:
                rrf += 1.0 / (self.rrf_k + vec_rank[idx])
            if bm25_scores[idx] > 0:
                rrf += 1.0 / (self.rrf_k + bm25_rank[idx])
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    rrf_score=rrf,
                    vector_score=vector_scores[idx],
                    bm25_score=bm25_scores[idx],
                )
            )

        results = [r for r in results if r.rrf_score > 0]
        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results[:top_k]
