from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    chunk_count: int
    char_count: int
    created_at: str


class UploadResponse(BaseModel):
    document: DocumentInfo
    message: str


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None
    history: list[ChatMessage] = Field(default_factory=list)


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None = None
    chunk_index: int
    score: float
    vector_score: float
    bm25_score: float
    text: str


class TelemetryInfo(BaseModel):
    request_id: str
    llm_provider: str
    embedding_provider: str
    retrieval_ms: float
    llm_ms: float
    total_ms: float
    chunks_retrieved: int
    context_tokens_est: int
    grounded: bool
    guardrail_flags: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    telemetry: TelemetryInfo


class MetricsSnapshot(BaseModel):
    document_count: int
    chunk_count: int
    total_queries: int
    refusal_count: int
    guardrail_triggers: int
    avg_retrieval_ms: float
    avg_llm_ms: float
    avg_total_ms: float
    active_llm_provider: str
    active_embedding_provider: str
