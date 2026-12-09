import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json"}


@dataclass
class ParsedSection:
    text: str
    page: int | None = None


class UnsupportedFileError(ValueError):
    """Raised when an uploaded file has an unsupported extension or empty content."""


def parse_document(filename: str, content: bytes) -> list[ParsedSection]:
    """Extract normalized text sections (with optional page numbers) from supported file types."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        return _parse_pdf(content)
    if ext in {".txt", ".md"}:
        text = content.decode("utf-8", errors="replace").strip()
        return [ParsedSection(text=text)] if text else []
    if ext == ".csv":
        return _parse_csv(content)
    if ext == ".json":
        return _parse_json(content)

    return []


def _parse_pdf(content: bytes) -> list[ParsedSection]:
    reader = PdfReader(io.BytesIO(content))
    sections: list[ParsedSection] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(ParsedSection(text=text, page=idx))
    return sections


def _parse_csv(content: bytes) -> list[ParsedSection]:
    text = content.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    lines: list[str] = []
    for row_idx, row in enumerate(reader, start=1):
        formatted = "; ".join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip())
        if formatted:
            lines.append(f"Row {row_idx}: {formatted}")
    joined = "\n".join(lines).strip()
    return [ParsedSection(text=joined)] if joined else []


def _parse_json(content: bytes) -> list[ParsedSection]:
    raw = content.decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    pretty = json.dumps(parsed, indent=2, ensure_ascii=False).strip()
    return [ParsedSection(text=pretty)] if pretty else []
