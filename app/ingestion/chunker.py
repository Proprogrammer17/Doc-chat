import hashlib
from dataclasses import dataclass
from app.ingestion.parser import ParsedSection


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    page: int | None
    text: str


SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_recursive(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split text along natural boundaries down to chunk_size."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sep = separators[0] if separators else ""
    next_seps = separators[1:] if len(separators) > 1 else []

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, next_seps)

    segments: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current.strip())
            if len(part) > chunk_size:
                segments.extend(_split_recursive(part, chunk_size, next_seps))
                current = ""
            else:
                current = part
    if current:
        segments.append(current.strip())

    return [s for s in segments if s]


def chunk_sections(
    sections: list[ParsedSection],
    doc_id: str,
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Chunk parsed document sections with overlap while preserving page metadata."""
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: list[TextChunk] = []
    chunk_idx = 0

    for section in sections:
        base_segments = _split_recursive(section.text, chunk_size, SEPARATORS)
        if not base_segments:
            continue

        for i, seg in enumerate(base_segments):
            if i > 0 and chunk_overlap > 0:
                tail = base_segments[i - 1][-chunk_overlap:].lstrip()
                combined = f"{tail} {seg}".strip() if tail else seg
            else:
                combined = seg

            digest = hashlib.sha1(f"{doc_id}:{chunk_idx}:{combined[:64]}".encode()).hexdigest()[:12]
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}_{chunk_idx}_{digest}",
                    doc_id=doc_id,
                    filename=filename,
                    chunk_index=chunk_idx,
                    page=section.page,
                    text=combined,
                )
            )
            chunk_idx += 1

    return chunks
