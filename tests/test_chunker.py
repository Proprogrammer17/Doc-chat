from app.ingestion.chunker import chunk_sections
from app.ingestion.parser import ParsedSection


def test_chunk_sections_preserves_pages_and_overlap():
    sections = [
        ParsedSection(text="First paragraph sentence one. " * 20, page=1),
        ParsedSection(text="Second page content here. " * 20, page=2),
    ]
    chunks = chunk_sections(
        sections=sections,
        doc_id="doc123",
        filename="test.pdf",
        chunk_size=200,
        chunk_overlap=40,
    )
    assert len(chunks) >= 4
    assert chunks[0].page == 1
    assert any(c.page == 2 for c in chunks)
    assert all(c.doc_id == "doc123" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
