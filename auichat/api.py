"""HTTP API: `GET /health` and `POST /chat`."""

import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

from auichat.config import get_settings
from auichat.rag import Answerer
from auichat.store import VectorStore

logger = logging.getLogger("auichat")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class Source(BaseModel):
    source: str
    page: int
    score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


class RateLimiter:
    """In-memory sliding window, per client IP. Good enough for a single instance."""

    def __init__(self, limit: int, window_seconds: float = 60):
        self.limit = limit
        self.window = window_seconds
        self.calls: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        calls = self.calls[key]
        while calls and now - calls[0] > self.window:
            calls.popleft()
        if len(calls) >= self.limit:
            return False
        calls.append(now)
        return True


def client_ip(request: Request) -> str:
    # The API only listens on localhost behind Tailscale Funnel, which sets
    # X-Forwarded-For, so the header can be trusted here.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(answerer: Answerer | None = None) -> FastAPI:
    settings = get_settings()
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.answerer = answerer or Answerer(settings, VectorStore(settings))
        yield

    app = FastAPI(title="AUIChat API", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health(request: Request) -> dict:
        try:
            points = request.app.state.answerer.store.count()
            return {"status": "ok", "qdrant": "ok", "points": points}
        except Exception:
            logger.exception("Qdrant health check failed")
            return {"status": "degraded", "qdrant": "unavailable", "points": 0}

    @app.post("/chat")
    def chat(body: ChatRequest, request: Request) -> ChatResponse:
        if not limiter.allow(client_ip(request)):
            raise HTTPException(429, "Too many questions, please wait a minute.")
        try:
            result = request.app.state.answerer.answer(body.question.strip())
        except genai_errors.APIError as exc:
            logger.warning("Gemini error: %s", exc)
            raise HTTPException(503, "The assistant is busy right now, please try again shortly.") from exc
        return ChatResponse(
            answer=result.text,
            sources=[Source(**vars(hit)) for hit in result.sources],
        )

    return app
