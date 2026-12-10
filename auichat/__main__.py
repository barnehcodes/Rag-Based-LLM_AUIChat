"""Command line entry point.

python -m auichat ingest            # chunk data/raw/*.pdf and index into Qdrant
python -m auichat ask "question"    # answer a question from the terminal
"""

import argparse
from pathlib import Path

from auichat import validation
from auichat.config import get_settings
from auichat.ingest import load_chunks
from auichat.rag import Answerer
from auichat.store import VectorStore

DEFAULT_PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def ingest(pdf_dir: Path) -> None:
    store = VectorStore(get_settings())
    chunks = load_chunks(pdf_dir)
    print("Chunks:", validation.validate_chunks(chunks, {p.stem.strip() for p in pdf_dir.glob("*.pdf")}))
    store.recreate_collection()
    indexed = store.upsert(chunks)
    print("Index:", validation.validate_index(store, expected_points=indexed))


def ask(question: str) -> None:
    settings = get_settings()
    answer = Answerer(settings, VectorStore(settings)).answer(question)
    print(answer.text, "\n")
    for i, hit in enumerate(answer.sources, start=1):
        print(f"[{i}] {hit.source}, page {hit.page} (score {hit.score:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(prog="auichat")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_cmd = commands.add_parser("ingest", help="index the PDFs into Qdrant")
    ingest_cmd.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    ask_cmd = commands.add_parser("ask", help="ask a question")
    ask_cmd.add_argument("question")

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(args.pdf_dir)
    else:
        ask(args.question)


if __name__ == "__main__":
    main()
