"""Tests for fusion, answer parsing, the Claude client (with a fake API) and question selection."""

from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from src import llm_client
from src.answer_format import extract_cited_doc_ids, format_passage, parse_answer
from src.eval.run_systems import select_questions
from src.retrieval.fusion import fuse_rankings
from src.trace import make_step, summarize_cost


def passage(chunk_id: str) -> dict:
    """Build a minimal passage for the tests."""
    return {"chunk_id": chunk_id, "doc_id": chunk_id.split("#")[0], "text": chunk_id, "score": 0.0,
            "title": "", "source": "", "date": ""}


def test_fuse_rankings_rewards_passages_found_by_both_retrievers() -> None:
    dense = [passage("a#0"), passage("b#0"), passage("c#0")]
    bm25 = [passage("c#0"), passage("d#0"), passage("a#0")]
    fused = fuse_rankings([dense, bm25], rrf_k=60)
    assert [item["chunk_id"] for item in fused][:2] == ["a#0", "c#0"]
    assert fused[0]["score"] == pytest.approx(1 / 61 + 1 / 63)


def test_parse_answer_reads_short_answer_explanation_and_citations() -> None:
    text = "ANSWER: Yes\nEXPLANATION: The bank raised rates [mh-010]. Both agree [mh-010, mh-200]; see [bbc-1833]."
    parsed = parse_answer(text)
    assert parsed["short_answer"] == "Yes"
    assert parsed["cited_doc_ids"] == ["mh-010", "mh-200", "bbc-1833"]


def test_parse_answer_without_format_uses_first_line() -> None:
    assert parse_answer("Insufficient information\nmore")["short_answer"] == "Insufficient information"


def test_extract_cited_doc_ids_ignores_other_brackets() -> None:
    assert extract_cited_doc_ids("[1] [note] [mh-001]") == ["mh-001"]


def test_format_passage_skips_empty_metadata() -> None:
    item = {**passage("bbc-1#0"), "source": "BBC News"}
    assert format_passage(item) == "[bbc-1] Source: BBC News\nbbc-1#0"


def test_summarize_cost_counts_only_llm_steps() -> None:
    llm_result = {"input_tokens": 100, "output_tokens": 20, "from_cache": False}
    trace = [make_step("retrieve", {}, {}, 0.5), make_step("answer", {}, {}, 2.0, llm_result)]
    assert summarize_cost(trace) == {"llm_calls": 1, "input_tokens": 100, "output_tokens": 20, "latency_seconds": 2.5}


def test_select_questions_alternates_types() -> None:
    questions = []
    for rank in range(3):
        for question_type in ["null", "inference"]:
            questions.append({"question_id": f"{question_type}{rank}", "question_type": question_type, "rank_in_type": rank})
    selected = select_questions(questions, limit=4)
    assert [item["question_type"] for item in selected] == ["inference", "null", "inference", "null"]


def fake_message(text: str) -> SimpleNamespace:
    """Build an object shaped like an anthropic Message."""
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=11, output_tokens=7),
    )


class FakeClient:
    """Stands in for anthropic.Anthropic: fails with 429 a given number of times, then answers."""

    def __init__(self, failures_before_success: int) -> None:
        self.calls = 0
        self.failures_left = failures_before_success
        self.messages = self

    def create(self, **request: dict) -> SimpleNamespace:
        self.calls += 1
        if self.failures_left > 0:
            self.failures_left -= 1
            response = httpx2.Response(429, request=httpx2.Request("POST", "https://api.example"))
            raise anthropic.RateLimitError("rate limited", response=response, body=None)
        return fake_message("ANSWER: Paris")


def make_test_config(tmp_path: Path) -> dict:
    """A config that writes the cache to a temporary folder and never really sleeps long."""
    return {
        "paths": {"cache_dir": str(tmp_path / "cache")},
        "llm": {"model": "test-model", "max_tokens": 100, "requests_per_minute": 6000, "max_attempts": 3,
                "backoff_base_seconds": 0, "backoff_max_seconds": 0},
    }


def test_call_claude_retries_on_429_then_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient(failures_before_success=2)
    monkeypatch.setattr(llm_client, "get_client", lambda: fake)
    monkeypatch.setattr(llm_client, "project_path", Path)
    config = make_test_config(tmp_path)
    first = llm_client.call_claude("system", "question", "low", config)
    second = llm_client.call_claude("system", "question", "low", config)
    assert first["text"] == "ANSWER: Paris" and first["from_cache"] is False
    assert second["from_cache"] is True and second["input_tokens"] == 11
    assert fake.calls == 3


def test_call_claude_gives_up_after_max_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient(failures_before_success=5)
    monkeypatch.setattr(llm_client, "get_client", lambda: fake)
    monkeypatch.setattr(llm_client, "project_path", Path)
    with pytest.raises(anthropic.RateLimitError):
        llm_client.call_claude("system", "other question", "low", make_test_config(tmp_path))
    assert fake.calls == 3


def test_build_request_sends_no_sampling_parameters() -> None:
    request = llm_client.build_request("system", "question", "low", {"model": "m", "max_tokens": 10})
    assert "temperature" not in request and "top_p" not in request and "top_k" not in request
    assert request["output_config"] == {"effort": "low"}
