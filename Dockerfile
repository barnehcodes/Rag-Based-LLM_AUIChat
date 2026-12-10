FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/models

WORKDIR /app
RUN useradd --create-home --uid 1000 app

COPY pyproject.toml README.md LICENSE ./
COPY auichat ./auichat
RUN pip install --no-cache-dir ".[api]"

# Bake the embedding models into the image so the container starts without downloads.
RUN python -c "from fastembed import TextEmbedding, SparseTextEmbedding; \
TextEmbedding('BAAI/bge-small-en-v1.5'); SparseTextEmbedding('Qdrant/bm25')" \
    && chown -R app:app /app/models

USER app
EXPOSE 8000
CMD ["uvicorn", "auichat.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
