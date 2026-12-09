import hashlib
from abc import ABC, abstractmethod
import httpx
import numpy as np
from app.config import Settings
from app.retrieval.bm25 import tokenize


class EmbeddingProvider(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return L2-normalized embedding vectors for each input text."""


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """
    Lightweight, zero-dependency deterministic embedding using signed feature hashing
    over unigrams and character 3-grams. Useful for offline/local runs without API keys.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"local-hash-{dim}d"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            tokens = tokenize(text)
            features: list[str] = list(tokens)
            for tok in tokens:
                if len(tok) >= 3:
                    features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest[:4], "little")
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[h % self.dim] += sign
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            vectors.append(vec.tolist())
        return vectors


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self.api_key = api_key
        self.model = model
        self.name = f"openai:{model}"
        self.dim = 1536 if "3-small" in model else 3072

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        data.sort(key=lambda item: item["index"])
        return [item["embedding"] for item in data]


class GeminiEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        self.api_key = api_key
        self.model = model
        self.name = f"gemini:{model}"
        self.dim = 768

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        models_to_try = [self.model]
        if self.model == "text-embedding-004":
            models_to_try.append("gemini-embedding-001")

        last_exc: Exception | None = None
        for model_name in models_to_try:
            requests = [
                {
                    "model": f"models/{model_name}",
                    "content": {"parts": [{"text": t}]},
                }
                for t in texts
            ]
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:batchEmbedContents",
                params={"key": self.api_key},
                json={"requests": requests},
                timeout=30.0,
            )
            if resp.status_code == 404 and model_name != models_to_try[-1]:
                continue
            try:
                resp.raise_for_status()
                self.model = model_name
                self.name = f"gemini:{model_name}"
                return [item["values"] for item in resp.json()["embeddings"]]
            except Exception as exc:
                last_exc = exc
        raise last_exc  # type: ignore[misc]


class OllamaEmbeddingProvider(EmbeddingProvider):
    def __init__(self, base_url: str, model: str = "nomic-embed-text") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"ollama:{model}"
        self.dim = 768

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["embeddings"]


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    choice = settings.embedding_provider
    if choice == "openai" or (choice == "auto" and settings.openai_api_key):
        return OpenAIEmbeddingProvider(settings.openai_api_key, settings.openai_embedding_model)
    if choice == "gemini" or (choice == "auto" and settings.gemini_api_key):
        return GeminiEmbeddingProvider(settings.gemini_api_key, settings.gemini_embedding_model)
    if choice == "ollama":
        return OllamaEmbeddingProvider(settings.ollama_base_url, settings.ollama_embedding_model)
    return LocalHashEmbeddingProvider()
