import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from app.ingestion.chunker import TextChunk
from app.models import DocumentInfo


@dataclass
class StoredChunk:
    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    page: int | None
    text: str
    embedding: np.ndarray


class SQLiteVectorStore:
    """
    Lightweight, persistent vector + metadata store backed by SQLite and NumPy.
    Designed to be zero-dependency and trivially swappable for pgvector/Qdrant in production.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS store_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                """
            )

    def add_document(
        self,
        doc_id: str,
        filename: str,
        file_type: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> DocumentInfo:
        created_at = datetime.now(timezone.utc).isoformat()
        char_count = sum(len(c.text) for c in chunks)
        doc_info = DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            file_type=file_type,
            chunk_count=len(chunks),
            char_count=char_count,
            created_at=created_at,
        )

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (doc_id, filename, file_type, chunk_count, char_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, filename, file_type, len(chunks), char_count, created_at),
            )
            rows = []
            for chunk, emb in zip(chunks, embeddings):
                arr = np.asarray(emb, dtype=np.float32)
                rows.append(
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.filename,
                        chunk.chunk_index,
                        chunk.page,
                        chunk.text,
                        arr.tobytes(),
                        int(arr.shape[0]),
                    )
                )
            conn.executemany(
                """
                INSERT INTO chunks (chunk_id, doc_id, filename, chunk_index, page, text, embedding, embedding_dim)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return doc_info

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, filename, file_type, chunk_count, char_count, created_at FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [DocumentInfo(**dict(r)) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def get_chunks(self, doc_ids: list[str] | None = None) -> list[StoredChunk]:
        query = "SELECT chunk_id, doc_id, filename, chunk_index, page, text, embedding FROM chunks"
        params: tuple[str, ...] = ()
        if doc_ids:
            placeholders = ",".join("?" for _ in doc_ids)
            query += f" WHERE doc_id IN ({placeholders})"
            params = tuple(doc_ids)

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            StoredChunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                filename=r["filename"],
                chunk_index=r["chunk_index"],
                page=r["page"],
                text=r["text"],
                embedding=np.frombuffer(r["embedding"], dtype=np.float32),
            )
            for r in rows
        ]

    def counts(self) -> tuple[int, int]:
        with self._lock, self._connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return int(doc_count), int(chunk_count)

    def get_meta(self, key: str) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM store_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO store_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def update_embeddings(self, chunk_ids: list[str], embeddings: list[list[float]]) -> None:
        rows = []
        for cid, emb in zip(chunk_ids, embeddings):
            arr = np.asarray(emb, dtype=np.float32)
            rows.append((arr.tobytes(), int(arr.shape[0]), cid))
        with self._lock, self._connect() as conn:
            conn.executemany(
                "UPDATE chunks SET embedding = ?, embedding_dim = ? WHERE chunk_id = ?",
                rows,
            )
