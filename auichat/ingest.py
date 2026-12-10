"""Turn the source PDFs into page-aware text chunks."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    text: str
    source: str
    page: int

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=\w)", "", text)  # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, max_words: int = 200, overlap_words: int = 40) -> list[str]:
    """Pack whole sentences into chunks of up to `max_words`, overlapping the
    previous chunk by roughly `overlap_words`."""
    if max_words <= overlap_words:
        raise ValueError("max_words must be larger than overlap_words")

    sentences = [s for s in SENTENCE_END.split(text) if s]
    chunks: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        words = sentence.split()
        # Hard-split sentences that are longer than a whole chunk (tables, lists).
        while len(words) > max_words:
            chunks.append(" ".join(words[:max_words]))
            words = words[max_words - overlap_words :]
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_words:] if overlap_words else []
        current.extend(words)

    if current:
        chunks.append(" ".join(current))
    return chunks


def load_chunks(
    pdf_dir: Path, max_words: int = 200, overlap_words: int = 40, min_words: int = 8
) -> list[Chunk]:
    pdfs = sorted(Path(pdf_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    chunks: list[Chunk] = []
    for pdf in pdfs:
        for page_number, page in enumerate(PdfReader(pdf).pages, start=1):
            text = clean_text(page.extract_text() or "")
            for piece in split_text(text, max_words, overlap_words):
                if len(piece.split()) < min_words:  # page numbers, running headers
                    continue
                chunks.append(Chunk(text=piece, source=pdf.stem.strip(), page=page_number))
    return chunks
