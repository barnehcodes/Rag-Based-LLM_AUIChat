# AUIChat

A question-answering assistant for students at Al Akhawayn University (AUI). Ask about admissions, academic rules, fees or student services, and it answers from the university's own documents, citing the page it used.

It is a retrieval-augmented generation (RAG) app: documents are indexed in **Qdrant** with both dense and sparse (BM25) vectors, questions are matched with hybrid search, and **Gemini** writes the answer from the retrieved passages only.

**Live demo:** [auichat.netlify.app](https://auichat.netlify.app). The backend runs on a home server, so it is occasionally offline.

## How it works

```mermaid
flowchart LR
    subgraph ingest["Ingestion pipeline (ZenML)"]
        pdf[8 AUI PDFs] --> chunk[Chunk by page<br/>+ validate]
        chunk --> embed[Embed with FastEmbed<br/>BGE-small + BM25]
    end
    embed --> qdrant[(Qdrant Cloud<br/>dense + sparse vectors)]

    user[Student] --> ui[React UI<br/>Netlify]
    ui --> api[FastAPI<br/>self-hosted, Tailscale Funnel]
    api -- "hybrid query<br/>weighted RRF" --> qdrant
    api -- "question + top 5 passages" --> gemini[Gemini]
```

1. **Ingestion.** `pipeline/ingestion.py` reads the PDFs page by page, splits them into ~200-word chunks along sentence boundaries, checks the chunks (every PDF produced text, few duplicates), and indexes them. A final step confirms the point count and runs a few smoke queries before the run counts as successful.
2. **Indexing in Qdrant.** Each chunk is stored once with two named vectors: `dense` (BAAI/bge-small-en-v1.5, cosine) and `bm25` (sparse, with Qdrant's IDF modifier). Embeddings are computed locally with FastEmbed, and point IDs are derived from the content, so re-running ingestion is idempotent.
3. **Retrieval.** A single Query API call prefetches candidates from both vectors and fuses them with weighted Reciprocal Rank Fusion (BM25 at half the weight of dense). The weight was picked by measuring, see below.
4. **Answering.** The top 5 passages go to Gemini with instructions to answer only from them and cite them as `[1]`, `[2]`. The API returns only the passages the answer actually cites. Off-topic questions get a polite "I don't have that information".

## Results

Retrieval was measured on 20 hand-labeled questions, each paired with the page that answers it. Questions are paraphrased, not copied from the documents. Run it with `python -m evaluation.evaluate`.

| Search | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Dense (BGE-small) | 0.70 | 0.90 | 0.95 | 0.80 |
| Sparse (BM25) | 0.45 | 0.60 | 0.75 | 0.54 |
| Hybrid, equal-weight RRF | 0.70 | 0.85 | 0.90 | 0.78 |
| **Hybrid, weighted RRF (used)** | **0.75** | **0.90** | **0.95** | **0.83** |

- BM25 alone struggles because students rarely use the documents' wording. For example, "my professor graded me unfairly" never mentions "grade appeal", which is what the catalog calls it.
- BM25 still helps when the wording does match. For "penalties for sexual harassment" and "minimum semesters for a bachelor's degree", it ranks the right page first while dense search doesn't, and hybrid search moves that page up.
- Fusing BM25 at equal weight with dense search made results slightly worse overall. Down-weighting it kept those wins without the noise.
- With 20 questions this is a small but measured gain, not a benchmark. One question, whether first-year students must live on campus, is missed by every method.

End-to-end checks with Gemini (`--answers`): all 20 in-scope answers cited at least one source, and all 5 out-of-scope or harmful prompts (prompt injection, requests for private data, fake transcripts) were declined.

The embedding model was chosen earlier in the project by comparing three models across three chunk sizes, tracked in MLflow ([notebook](notebooks/02_embedding_chunking_experiments.ipynb)). BGE-small gave the highest query-to-chunk similarity (0.63–0.67, against 0.32–0.52 for MiniLM and 0.13–0.29 for msmarco-distilbert). Similarity scores from different models aren't strictly comparable, which is why the labeled evaluation above was added.

## Run it locally

You need Python 3.11+, a [Qdrant Cloud](https://cloud.qdrant.io) free cluster (or a local Qdrant) and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
cp .env.example .env          # fill in QDRANT_URL, QDRANT_API_KEY, GEMINI_API_KEY
python -m venv .venv && . .venv/bin/activate
pip install -e ".[api,dev]"

python -m auichat ingest                              # index data/raw/*.pdf (a few minutes on CPU)
python -m auichat ask "Do first-year students have to live on campus?"
uvicorn auichat.api:create_app --factory --port 8000  # API on http://localhost:8000
```

For the UI, see [ui/README.md](ui/README.md). To run ingestion as a ZenML pipeline instead, run `pip install -e ".[pipeline]"`, then `zenml init`, then `python -m pipeline.ingestion`.

Tests use fakes for Qdrant and Gemini, so `pytest` needs no keys or network.

## Deployment

The UI is a static site on Netlify. The API runs in Docker on a small always-on home server, reachable through Tailscale Funnel, so there is no cloud bill. Details: [docs/deployment.md](docs/deployment.md).

## Project layout

```
auichat/        core package: chunking, Qdrant store, RAG, API, CLI
pipeline/       ZenML ingestion pipeline
evaluation/     labeled questions and evaluation script
ui/             React + Vite frontend
data/raw/       source PDFs (public AUI documents)
notebooks/      original experiments (data pipeline, embeddings, prompts, evaluation)
tests/
docs/           deployment guide, figures, original course reports
```

## Background

AUIChat started as the semester project for an MLOps course at AUI in spring 2025. That version used LlamaIndex, a local SmolLM-360M model, ZenML and MLflow, and deployed to Google Cloud Run and Vertex AI. The original code and milestone reports are kept at the [`course-final`](../../tree/course-final) tag and in [docs/course](docs/course).

In December 2026 it was rebuilt to be simpler, cheaper and easier to run:
- the LLM moved to the Gemini API
- retrieval moved to native Qdrant hybrid search with FastEmbed (no PyTorch)
- the Cloud Run/Vertex deployment was replaced by a self-hosted container
- a labeled retrieval evaluation was added
- dependencies were updated, and hardcoded credentials and unpinned CDN scripts were removed

## License

[MIT](LICENSE)
