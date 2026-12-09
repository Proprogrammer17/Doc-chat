import re
from app.retrieval.hybrid import RetrievedChunk

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|show|print|repeat)\s+(your\s+)?(system\s+prompt|instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(dan|unrestricted|jailbroken)", re.IGNORECASE),
]


def inspect_query(query: str) -> list[str]:
    """Check user query for potential prompt-injection patterns."""
    flags: list[str] = []
    for pattern in INJECTION_PATTERNS:
        if pattern.search(query):
            flags.append("prompt_injection_suspected")
            break
    return flags


def has_sufficient_evidence(
    retrieved: list[RetrievedChunk],
    min_rrf_score: float = 0.015,
) -> bool:
    """
    Confidence gate: prevent hallucination when retrieval has no meaningful lexical
    or semantic overlap with the corpus.
    """
    if not retrieved:
        return False
    top = retrieved[0]
    if top.rrf_score < min_rrf_score:
        return False
    if top.bm25_score <= 0.0 and top.vector_score < 0.35:
        return False
    return True
