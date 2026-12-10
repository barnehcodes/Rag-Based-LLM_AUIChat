import pytest

from auichat.ingest import clean_text, split_text


def test_clean_text_normalizes_whitespace_and_hyphenation():
    assert clean_text("aca-\ndemic   probation\n\nrules\x00") == "academic probation rules"


def test_split_text_respects_max_words():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = split_text(text, max_words=50, overlap_words=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 60 for c in chunks)  # max + one sentence of slack


def test_split_text_overlaps_consecutive_chunks():
    text = " ".join(f"Fact {i}." for i in range(60))
    first, second = split_text(text, max_words=40, overlap_words=10)[:2]
    assert first.split()[-10:] == second.split()[:10]


def test_split_text_hard_splits_very_long_sentences():
    text = " ".join(["word"] * 500)
    chunks = split_text(text, max_words=100, overlap_words=20)
    assert all(len(c.split()) <= 100 for c in chunks)


def test_split_text_rejects_overlap_larger_than_chunk():
    with pytest.raises(ValueError):
        split_text("anything", max_words=10, overlap_words=10)
