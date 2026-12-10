import pytest

from auichat.ingest import Chunk
from auichat.validation import ValidationError, validate_chunks


def chunk(text, source="Catalog", page=1):
    return Chunk(text=text, source=source, page=page)


def test_validate_chunks_reports_stats():
    report = validate_chunks([chunk("one two three"), chunk("four five", source="FAQ")])
    assert report["chunks"] == 2
    assert report["sources"] == {"Catalog": 1, "FAQ": 1}
    assert report["avg_words"] == 2.5


def test_validate_chunks_fails_on_empty_input():
    with pytest.raises(ValidationError):
        validate_chunks([])


def test_validate_chunks_fails_when_a_pdf_produced_no_text():
    with pytest.raises(ValidationError, match="Handbook"):
        validate_chunks([chunk("text")], expected_sources={"Catalog", "Handbook"})


def test_validate_chunks_fails_on_many_duplicates():
    with pytest.raises(ValidationError, match="duplicate"):
        validate_chunks([chunk("same text")] * 10)
