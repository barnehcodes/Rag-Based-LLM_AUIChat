"""Retrieve context from Qdrant and generate a grounded answer with Gemini."""

import logging
import re
from dataclasses import dataclass

from google import genai
from google.genai import errors, types

from auichat.config import Settings
from auichat.store import Hit, VectorStore

logger = logging.getLogger("auichat")

SYSTEM_PROMPT = """You are AUIChat, an assistant that answers questions from students \
of Al Akhawayn University (AUI) about academic affairs, admissions and student services.

Rules:
- Answer ONLY from the numbered context passages. Do not use outside knowledge.
- If the passages do not contain the answer, reply that you don't have that information \
in the AUI documents and recommend contacting the relevant AUI office. Do not cite anything.
- Cite the passages you used inline, like [1] or [2][3].
- Be concise. Use short paragraphs or bullet points."""

NO_CONTEXT_ANSWER = (
    "I couldn't find anything about that in the AUI documents I have. "
    "Try rephrasing, or contact the relevant AUI office directly."
)

CITATION = re.compile(r"\[(\d+)\]")
RETRYABLE_STATUS = {429, 500, 503}


@dataclass
class Answer:
    text: str
    sources: list[Hit]


def build_prompt(question: str, hits: list[Hit]) -> str:
    passages = "\n\n".join(
        f"[{i}] ({hit.source}, page {hit.page})\n{hit.text}" for i, hit in enumerate(hits, start=1)
    )
    return f"Context passages:\n\n{passages}\n\nQuestion: {question}"


def cited_sources(text: str, hits: list[Hit]) -> list[Hit]:
    """Keep only the passages the answer actually cites, in citation order."""
    cited = dict.fromkeys(int(n) for n in CITATION.findall(text))
    return [hits[n - 1] for n in cited if 1 <= n <= len(hits)]


class Answerer:
    def __init__(self, settings: Settings, store: VectorStore, client: genai.Client | None = None):
        if client is None and not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        self.settings = settings
        self.store = store
        self.client = client or genai.Client(api_key=settings.gemini_api_key)

    def answer(self, question: str) -> Answer:
        hits = self.store.search(question)
        if not hits:
            return Answer(text=NO_CONTEXT_ANSWER, sources=[])

        text = self._generate(build_prompt(question, hits)) or NO_CONTEXT_ANSWER
        return Answer(text=text, sources=cited_sources(text, hits))

    def _generate(self, prompt: str) -> str:
        config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2)
        models = [m for m in (self.settings.gemini_model, self.settings.gemini_fallback_model) if m]
        for model in models:
            try:
                response = self.client.models.generate_content(model=model, contents=prompt, config=config)
                return (response.text or "").strip()
            except errors.APIError as exc:
                if exc.code not in RETRYABLE_STATUS or model == models[-1]:
                    raise
                logger.warning("%s unavailable (%s), trying fallback model", model, exc.code)
        raise RuntimeError("No Gemini model configured")
