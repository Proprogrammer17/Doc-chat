from pathlib import Path
from fastapi.testclient import TestClient
from app import main
from app.llm.providers import LocalExtractiveProvider
from app.retrieval.embeddings import LocalHashEmbeddingProvider
from app.retrieval.vector_store import SQLiteVectorStore
from app.retrieval.hybrid import HybridRetriever


def _setup_isolated_store(tmp_path: Path):
    isolated_store = SQLiteVectorStore(tmp_path / "api_test.db")
    main.store = isolated_store
    main.embedder = LocalHashEmbeddingProvider()
    main.llm_provider = LocalExtractiveProvider()
    main.retriever = HybridRetriever(store=isolated_store, embedder=main.embedder)


def test_end_to_end_upload_chat_and_refusal(tmp_path: Path):
    _setup_isolated_store(tmp_path)
    client = TestClient(main.app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Upload a markdown document
    resp = client.post(
        "/api/documents",
        files={"file": ("policy.md", b"The rollback SLA is 5 minutes for Sev-1.", "text/markdown")},
    )
    assert resp.status_code == 201
    doc_id = resp.json()["document"]["doc_id"]

    # Grounded query
    chat_ok = client.post("/api/chat", json={"query": "What is the rollback SLA?"})
    assert chat_ok.status_code == 200
    body = chat_ok.json()
    assert body["telemetry"]["grounded"] is True
    assert len(body["citations"]) == 1
    assert "5 minutes" in body["answer"]

    # Out-of-scope query triggers refusal guardrail
    chat_refuse = client.post("/api/chat", json={"query": "chocolate chip cookie recipe"})
    assert chat_refuse.status_code == 200
    refuse_body = chat_refuse.json()
    assert refuse_body["telemetry"]["grounded"] is False
    assert "low_retrieval_confidence" in refuse_body["telemetry"]["guardrail_flags"]

    # Metrics reflect queries
    metrics = client.get("/api/metrics").json()
    assert metrics["document_count"] == 1
    assert metrics["total_queries"] >= 2

    # Sync workspace knowledge base
    sync_resp = client.post("/api/documents/sync-workspace")
    assert sync_resp.status_code == 200
    assert len(sync_resp.json()) >= 1

    # Out-of-scope query against workspace docs must also refuse
    oos_resp = client.post("/api/chat", json={"query": "What are the Q4 marketing budget figures?"})
    assert oos_resp.status_code == 200
    assert oos_resp.json()["telemetry"]["grounded"] is False

    # Delete document
    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
