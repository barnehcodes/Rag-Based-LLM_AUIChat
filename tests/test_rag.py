import pytest
from google.genai import errors

from auichat.config import get_settings
from auichat.rag import NO_CONTEXT_ANSWER, Answerer, build_prompt, renumber_citations
from auichat.store import Hit
from tests.conftest import HITS, FakeStore, fake_genai_client


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "x", "status": "x"}})


def test_build_prompt_numbers_passages_with_source_and_page():
    prompt = build_prompt("Who can apply?", HITS)
    assert "[1] (PiP 24-25, page 1)" in prompt
    assert "[2] (Counseling FAQ, page 4)" in prompt
    assert prompt.endswith("Question: Who can apply?")


def test_renumber_citations_matches_returned_sources():
    text, sources = renumber_citations("See [2] and [1][2].", HITS)
    assert sources == [HITS[1], HITS[0]]
    assert text == "See [1] and [2][1]."


def test_renumber_citations_merges_passages_from_the_same_page():
    same_page = [HITS[0], Hit(text="More PiP text.", source="PiP 24-25", page=1, score=0.4), HITS[1]]
    text, sources = renumber_citations("Recent graduates only [1][2]. Confidential [3].", same_page)
    assert text == "Recent graduates only [1]. Confidential [2]."
    assert sources == [HITS[0], HITS[1]]


def test_renumber_citations_drops_invalid_references():
    assert renumber_citations("No citations here.", HITS) == ("No citations here.", [])
    assert renumber_citations("Bad ref[7].", HITS) == ("Bad ref.", [])


def test_answer_returns_text_and_cited_sources():
    client, _ = fake_genai_client(["Recent graduates can apply [1]."])
    answer = Answerer(get_settings(), FakeStore(), client).answer("Who can apply?")
    assert answer.text == "Recent graduates can apply [1]."
    assert answer.sources == [HITS[0]]


def test_answer_without_hits_skips_the_llm():
    client, calls = fake_genai_client([])
    answer = Answerer(get_settings(), FakeStore(hits=[]), client).answer("anything")
    assert answer.text == NO_CONTEXT_ANSWER
    assert calls == []


def test_answer_falls_back_to_second_model_when_first_is_overloaded():
    client, calls = fake_genai_client([api_error(503), "Fallback answer [1]."])
    settings = get_settings()
    answer = Answerer(settings, FakeStore(), client).answer("q")
    assert calls == [settings.gemini_model, settings.gemini_fallback_model]
    assert answer.text == "Fallback answer [1]."


def test_non_retryable_errors_are_raised():
    client, calls = fake_genai_client([api_error(400)])
    with pytest.raises(errors.APIError):
        Answerer(get_settings(), FakeStore(), client).answer("q")
    assert len(calls) == 1
