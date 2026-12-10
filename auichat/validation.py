"""Data checks run by the ingestion pipeline before and after indexing."""

from collections import Counter

from auichat.ingest import Chunk
from auichat.store import VectorStore

# (query, substring expected in the source of at least one top-k hit)
SMOKE_QUERIES = [
    ("What are the requirements for the PiP program?", "PiP"),
    ("What counseling services are available?", "Counseling"),
    ("What GPA do transfer students need?", "Transfer"),
    ("When is a student placed on academic probation?", "Catalog"),
]


class ValidationError(Exception):
    pass


def validate_chunks(chunks: list[Chunk], expected_sources: set[str] | None = None) -> dict:
    if not chunks:
        raise ValidationError("No chunks were produced")

    per_source = Counter(c.source for c in chunks)
    if expected_sources and (missing := expected_sources - per_source.keys()):
        raise ValidationError(f"No text extracted from: {sorted(missing)}")

    duplicates = len(chunks) - len({c.text for c in chunks})
    if duplicates / len(chunks) > 0.05:
        raise ValidationError(f"{duplicates} duplicate chunks (more than 5%)")

    lengths = [len(c.text.split()) for c in chunks]
    return {
        "chunks": len(chunks),
        "sources": dict(per_source),
        "duplicates": duplicates,
        "avg_words": round(sum(lengths) / len(lengths), 1),
    }


def validate_index(store: VectorStore, expected_points: int) -> dict:
    points = store.count()
    if points != expected_points:
        raise ValidationError(f"Collection has {points} points, expected {expected_points}")

    failures = []
    for query, expected in SMOKE_QUERIES:
        if not any(expected in hit.source for hit in store.search(query)):
            failures.append(query)
    if failures:
        raise ValidationError(f"Smoke queries did not retrieve the expected source: {failures}")

    return {"points": points, "smoke_queries_passed": len(SMOKE_QUERIES)}
