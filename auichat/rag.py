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


def renumber_citations(text: str, hits: list[Hit]) -> tuple[str, list[Hit]]:
    """Keep only the passages the answer cites and renumber the citations to match.

    Passages from the same page are merged into one source, so "[4][5]" for two
    chunks of one page becomes "[1]". Citations to passages that don't exist are dropped.
    """
    sources: list[Hit] = []
    number_for_page: dict[tuple[str, int], int] = {}

    def replace(match: re.Match) -> str:
        n = int(match.group(1))
        if not 1 <= n <= len(hits):
            return ""
        hit = hits[n - 1]
        key = (hit.source, hit.page)
        if key not in number_for_page:
            sources.append(hit)
            number_for_page[key] = len(sources)
        return f"[{number_for_page[key]}]"

    text = CITATION.sub(replace, text)
    text = re.sub(r"(\[\d+\])(?:\1)+", r"\1", text)  # "[1][1]" -> "[1]"
    return text, sources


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
        text, sources = renumber_citations(text, hits)
        return Answer(text=text, sources=sources)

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
