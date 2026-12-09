from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider selection
    llm_provider: Literal["auto", "openai", "gemini", "ollama", "local"] = "auto"
    embedding_provider: Literal["auto", "openai", "gemini", "ollama", "local"] = "auto"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_embedding_model: str = "nomic-embed-text"

    # RAG tuning
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 5
    max_context_tokens: int = 3000
    min_relevance_score: float = 0.015

    # Storage & limits
    data_dir: Path = Path("./data")
    max_file_size_mb: int = 15
    log_level: str = "INFO"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.db"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


settings = Settings()
