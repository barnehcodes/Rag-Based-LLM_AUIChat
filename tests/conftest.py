from types import SimpleNamespace

import pytest

from auichat.config import get_settings
from auichat.rag import Answer
from auichat.store import Hit


@pytest.fixture(autouse=True)
def settings_env(monkeypatch):
    """Isolated settings: never read the developer's .env or call real services."""
    monkeypatch.chdir("/")  # no .env here
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.test")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://auichat.example")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


HITS = [
    Hit(text="PiP applicants must be recent graduates.", source="PiP 24-25", page=1, score=0.9),
    Hit(text="Counseling is confidential.", source="Counseling FAQ", page=4, score=0.5),
]


class FakeStore:
    def __init__(self, hits=HITS, points=42):
        self.hits = hits
        self.points = points

    def search(self, query, limit=None, mode="hybrid"):
        return self.hits

    def count(self):
        return self.points


class FakeAnswerer:
    def __init__(self, store=None):
        self.store = store or FakeStore()

    def answer(self, question):
        return Answer(text=f"Answer to: {question} [1]", sources=self.store.hits[:1])


def fake_genai_client(responses):
    """A stand-in for genai.Client whose generate_content pops `responses` in order;
    exceptions in the list are raised instead of returned."""
    calls = []

    def generate_content(model, contents, config):
        calls.append(model)
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), calls
