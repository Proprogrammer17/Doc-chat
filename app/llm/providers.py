import re
from abc import ABC, abstractmethod
import httpx
from app.config import Settings
from app.llm.prompt import SYSTEM_PROMPT, format_history
from app.models import ChatMessage
from app.retrieval.bm25 import tokenize
from app.retrieval.hybrid import RetrievedChunk


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def generate(
        self,
        query: str,
        context: str,
        retrieved: list[RetrievedChunk],
        history: list[ChatMessage],
    ) -> str:
        """Generate a grounded answer from query + retrieved context."""


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model
        self.name = f"openai:{model}"

    def generate(
        self,
        query: str,
        context: str,
        retrieved: list[RetrievedChunk],
        history: list[ChatMessage],
    ) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(format_history(history))
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            }
        )
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "temperature": 0.1},
            timeout=45.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        self.api_key = api_key
        self.model = model
        self.name = f"gemini:{model}"

    def generate(
        self,
        query: str,
        context: str,
        retrieved: list[RetrievedChunk],
        history: list[ChatMessage],
    ) -> str:
        contents = []
        for msg in format_history(history):
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
        contents.append(
            {
                "role": "user",
                "parts": [{"text": f"Context:\n{context}\n\nQuestion: {query}"}],
            }
        )

        models_to_try = [self.model]
        if self.model == "gemini-2.5-flash":
            models_to_try.extend(["gemini-3.5-flash-lite", "gemini-flash-latest"])

        last_exc: Exception | None = None
        for model_name in models_to_try:
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                params={"key": self.api_key},
                json={
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": contents,
                    "generationConfig": {"temperature": 0.1},
                },
                timeout=45.0,
            )
            if resp.status_code == 404 and model_name != models_to_try[-1]:
                continue
            try:
                resp.raise_for_status()
                self.model = model_name
                self.name = f"gemini:{model_name}"
                candidates = resp.json()["candidates"]
                return candidates[0]["content"]["parts"][0]["text"].strip()
            except Exception as exc:
                last_exc = exc
        raise last_exc  # type: ignore[misc]


class OllamaProvider(LLMProvider):
    def __init__(self, base_url: str, model: str = "llama3.2") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"ollama:{model}"

    def generate(
        self,
        query: str,
        context: str,
        retrieved: list[RetrievedChunk],
        history: list[ChatMessage],
    ) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(format_history(history))
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            }
        )
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False},
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


class LocalExtractiveProvider(LLMProvider):
    """
    Local extractive synthesizer that selects the highest-overlap sentences
    from retrieved chunks with inline citations when no remote LLM is configured.
    """

    name = "local-extractive"

    def generate(
        self,
        query: str,
        context: str,
        retrieved: list[RetrievedChunk],
        history: list[ChatMessage],
    ) -> str:
        q_terms = set(tokenize(query))
        scored_sentences: list[tuple[int, int, str]] = []
        seen_normalized: set[str] = set()

        for idx, item in enumerate(retrieved, start=1):
            sentences = re.split(r"(?<=[.!?])\s+|\n+", item.chunk.text.strip())
            for sent in sentences:
                cleaned = re.sub(r"^[-*•#\s]+", "", sent).strip()
                if len(cleaned) < 20:
                    continue
                norm_key = re.sub(r"\s+", " ", cleaned.lower())
                if norm_key in seen_normalized:
                    continue
                seen_normalized.add(norm_key)

                s_terms = set(tokenize(cleaned))
                overlap = len(q_terms & s_terms)
                scored_sentences.append((overlap, -idx, f"{cleaned} [{idx}]"))

        scored_sentences.sort(key=lambda x: (x[0], x[1]), reverse=True)
        top_bullets = [s[2] for s in scored_sentences[:4]]
        if not top_bullets and retrieved:
            top_bullets = [f"{retrieved[0].chunk.text[:280].strip()}... [1]"]

        body = "\n".join(f"- {b}" for b in top_bullets)
        return (
            f"Based on the uploaded documents:\n\n{body}\n\n"
            "_(Running in local extractive mode — set `OPENAI_API_KEY`, `GEMINI_API_KEY`, "
            "or `LLM_PROVIDER=ollama` in `.env` for generative LLM synthesis.)_"
        )


def create_llm_provider(settings: Settings) -> LLMProvider:
    choice = settings.llm_provider
    if choice == "openai" or (choice == "auto" and settings.openai_api_key):
        return OpenAIProvider(settings.openai_api_key, settings.openai_model)
    if choice == "gemini" or (choice == "auto" and settings.gemini_api_key):
        return GeminiProvider(settings.gemini_api_key, settings.gemini_model)
    if choice == "ollama":
        return OllamaProvider(settings.ollama_base_url, settings.ollama_model)
    return LocalExtractiveProvider()
