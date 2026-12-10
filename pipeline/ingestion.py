"""ZenML ingestion pipeline.

    load_documents -> validate_chunks -> index_chunks -> validate_index

Run with:  python -m pipeline.ingestion
"""

from pathlib import Path

from zenml import log_metadata, pipeline, step

from auichat import validation
from auichat.config import get_settings
from auichat.ingest import Chunk, load_chunks
from auichat.store import VectorStore

PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


@step
def load_documents(pdf_dir: str, max_words: int = 200, overlap_words: int = 40) -> list[dict]:
    chunks = load_chunks(Path(pdf_dir), max_words=max_words, overlap_words=overlap_words)
    return [c.to_dict() for c in chunks]


@step
def validate_chunks(chunks: list[dict], pdf_dir: str) -> list[dict]:
    expected = {p.stem.strip() for p in Path(pdf_dir).glob("*.pdf")}
    report = validation.validate_chunks([Chunk(**c) for c in chunks], expected)
    log_metadata(metadata={"chunk_report": report})
    return chunks


@step
def index_chunks(chunks: list[dict]) -> int:
    store = VectorStore(get_settings())
    store.recreate_collection()
    return store.upsert(Chunk(**c) for c in chunks)


@step
def validate_index(indexed: int) -> dict:
    report = validation.validate_index(VectorStore(get_settings()), expected_points=indexed)
    log_metadata(metadata={"index_report": report})
    return report


@pipeline(enable_cache=False)
def ingestion_pipeline(pdf_dir: str = str(PDF_DIR)):
    chunks = load_documents(pdf_dir)
    valid = validate_chunks(chunks, pdf_dir)
    indexed = index_chunks(valid)
    validate_index(indexed)


if __name__ == "__main__":
    ingestion_pipeline()
