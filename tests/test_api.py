import pytest
from fastapi.testclient import TestClient

from auichat.api import create_app
from tests.conftest import FakeAnswerer, FakeStore


@pytest.fixture
def client():
    with TestClient(create_app(answerer=FakeAnswerer())) as c:
        yield c


def test_health_reports_point_count(client):
    assert client.get("/health").json() == {"status": "ok", "qdrant": "ok", "points": 42}


def test_health_degrades_when_qdrant_fails():
    class BrokenStore(FakeStore):
        def count(self):
            raise ConnectionError("down")

    with TestClient(create_app(answerer=FakeAnswerer(BrokenStore()))) as c:
        assert c.get("/health").json()["qdrant"] == "unavailable"


def test_chat_returns_answer_and_sources(client):
    body = client.post("/chat", json={"question": "Who can apply to PiP?"}).json()
    assert body["answer"] == "Answer to: Who can apply to PiP? [1]"
    assert body["sources"][0]["source"] == "PiP 24-25"
    assert body["sources"][0]["page"] == 1


@pytest.mark.parametrize("question", ["", "x" * 501])
def test_chat_rejects_empty_or_huge_questions(client, question):
    assert client.post("/chat", json={"question": question}).status_code == 422


def test_chat_is_rate_limited_per_ip(client):
    statuses = [
        client.post("/chat", json={"question": "hi"}, headers={"X-Forwarded-For": "1.2.3.4"}).status_code
        for _ in range(4)
    ]
    assert statuses == [200, 200, 200, 429]
    # a different client is not affected
    other = client.post("/chat", json={"question": "hi"}, headers={"X-Forwarded-For": "5.6.7.8"})
    assert other.status_code == 200


def test_cors_allows_only_configured_origin(client):
    allowed = client.options(
        "/chat",
        headers={"Origin": "https://auichat.example", "Access-Control-Request-Method": "POST"},
    )
    assert allowed.headers["access-control-allow-origin"] == "https://auichat.example"

    blocked = client.options(
        "/chat",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in blocked.headers
