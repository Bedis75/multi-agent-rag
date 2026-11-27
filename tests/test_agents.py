"""Tests for the multi-agent graph, with a fake Claude and a fake retriever (no API calls)."""

import pytest

from src.agents import answer_agent, graph, grader_agent, query_agent, retrieval_agent, router_agent
from src.agents.grader_agent import choose_next_step, read_relevant_passages
from src.agents.query_agent import read_sub_questions
from src.agents.retrieval_agent import append_new_passages, interleave_rankings
from src.baselines import rag_answer

CONFIG = {
    "agents": {"max_grader_loops": 1, "max_sub_questions": 4},
    "llm": {"effort": {"router": "low", "query": "low", "grader": "low", "answer": "medium", "baseline_answer": "medium"}},
}


def passage(chunk_id: str) -> dict:
    """Build a minimal passage for the tests."""
    return {"chunk_id": chunk_id, "doc_id": chunk_id.split("#")[0], "text": f"text of {chunk_id}",
            "score": 1.0, "title": "", "source": "", "date": ""}


def fake_retriever(resources: dict, query: str, config: dict) -> list[dict]:
    """Return two passages whose ids depend on the query."""
    key = query.split()[0].lower()
    return [passage(f"mh-{len(key)}0#0"), passage(f"mh-{len(key)}1#0")]


def make_fake_claude(replies: dict, calls: list) -> callable:
    """Return a fake call_claude that answers according to which agent's prompt it receives."""
    prompts = {
        router_agent.ROUTER_PROMPT: "router", grader_agent.GRADER_PROMPT: "grader",
        # The answer agent and B2 share the same prompt text, so both count as "answer".
        answer_agent.ANSWER_PROMPT: "answer",
    }

    def fake_call_claude(system_prompt: str, user_message: str, effort: str, config: dict) -> dict:
        agent = prompts.get(system_prompt, "query")
        calls.append(agent)
        reply = replies[agent]
        text = reply.pop(0) if isinstance(reply, list) else reply
        return {"text": text, "input_tokens": 10, "output_tokens": 5, "duration_seconds": 0.1, "from_cache": False}

    return fake_call_claude


@pytest.fixture
def patch_agents(monkeypatch: pytest.MonkeyPatch) -> callable:
    """Install the fake Claude and retriever in every agent module."""
    def install(replies: dict) -> list:
        calls = []
        fake = make_fake_claude(replies, calls)
        for module in [router_agent, query_agent, grader_agent, answer_agent, rag_answer]:
            monkeypatch.setattr(module, "call_claude", fake)
        monkeypatch.setattr(retrieval_agent, "retrieve_hybrid_reranked", fake_retriever)
        monkeypatch.setattr(graph, "retrieve_hybrid_reranked", fake_retriever)
        return calls
    return install


ANSWER_REPLY = "ANSWER: Yes\nEXPLANATION: Both agree [mh-50]."


def test_simple_question_takes_the_b2_path(patch_agents: callable) -> None:
    calls = patch_agents({"router": '{"route": "simple"}', "answer": ANSWER_REPLY})
    record = graph.answer_multi_agent("Who won?", {}, CONFIG)
    assert calls == ["router", "answer"]
    assert [step["step"] for step in record["trace"]] == ["router_agent", "retrieve_hybrid_reranked", "write_rag_answer"]
    assert record["route"] == "simple" and record["llm_calls"] == 2 and record["short_answer"] == "Yes"


def test_complex_question_loops_once_through_the_grader(patch_agents: callable) -> None:
    calls = patch_agents({
        "router": '{"route": "complex"}',
        "query": '{"sub_questions": ["alpha one", "beta two"]}',
        "grader": ['{"relevant_passages": [1], "sufficient": false, "new_query": "zz three"}',
                   '{"relevant_passages": [1, 5], "sufficient": false, "new_query": "delta four"}'],
        "answer": ANSWER_REPLY,
    })
    record = graph.answer_multi_agent("Do they agree?", {}, CONFIG)
    # The second grader also asks for more, but the loop limit (1) sends it to the answer agent.
    assert calls == ["router", "query", "grader", "grader", "answer"]
    assert record["grader_loops"] == 1 and record["llm_calls"] == 5
    assert [step["step"] for step in record["trace"]] == [
        "router_agent", "query_agent", "retrieval_agent", "grader_agent", "retrieval_agent", "grader_agent", "answer_agent"]
    assert len(record["passages"]) == 2


def test_ablations_remove_their_agent(patch_agents: callable) -> None:
    replies = {"router": '{"route": "complex"}', "query": '{"sub_questions": ["alpha"]}',
               "grader": '{"relevant_passages": [1], "sufficient": true}', "answer": ANSWER_REPLY}
    assert "router" not in _calls_for(patch_agents, replies, graph.answer_without_router)
    assert "query" not in _calls_for(patch_agents, replies, graph.answer_without_query_agent)
    assert "grader" not in _calls_for(patch_agents, replies, graph.answer_without_grader)


def _calls_for(patch_agents: callable, replies: dict, system: callable) -> list:
    """Run one system with fresh fake replies and return the agents Claude was called for."""
    calls = patch_agents(dict(replies))
    system("Question?", {}, CONFIG)
    return calls


def test_interleave_and_append_skip_duplicates() -> None:
    first = [passage("a#0"), passage("b#0")]
    second = [passage("c#0"), passage("a#0"), passage("d#0")]
    assert [item["chunk_id"] for item in interleave_rankings([first, second])] == ["a#0", "c#0", "b#0", "d#0"]
    assert [item["chunk_id"] for item in append_new_passages(first, second)] == ["a#0", "b#0", "c#0", "d#0"]


def test_grader_helpers_ignore_bad_numbers_and_respect_the_loop_limit() -> None:
    passages = [passage("a#0"), passage("b#0")]
    assert read_relevant_passages({"relevant_passages": [2, 7, "x", 2]}, passages) == [passages[1]]
    wants_more = {"sufficient": False, "new_query": "more"}
    assert choose_next_step(wants_more, loops_done=0, max_loops=1) == "retrieve"
    assert choose_next_step(wants_more, loops_done=1, max_loops=1) == "answer"
    assert choose_next_step({"sufficient": False, "new_query": ""}, loops_done=0, max_loops=1) == "answer"


def test_query_agent_falls_back_to_the_question() -> None:
    assert read_sub_questions("not json", "Original?", 4) == ["Original?"]
    assert read_sub_questions('{"sub_questions": ["a", "b", "c", "d", "e"]}', "Q", 4) == ["a", "b", "c", "d"]


def test_answer_agent_uses_the_same_rules_as_b2() -> None:
    assert answer_agent.ANSWER_PROMPT == rag_answer.RAG_ANSWER_PROMPT
