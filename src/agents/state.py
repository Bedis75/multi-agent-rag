"""The state that flows through the LangGraph multi-agent graph."""

from typing import TypedDict


class AgentState(TypedDict):
    """Everything the agents read and write while answering one question."""

    question: str
    route: str
    sub_questions: list[str]
    pending_queries: list[str]
    passages: list[dict]
    retained_passages: list[dict]
    loops_done: int
    next_step: str
    short_answer: str
    explanation: str
    cited_doc_ids: list[str]
    raw_answer: str
    trace: list[dict]


def initial_state(question: str) -> AgentState:
    """Return the empty state for a new question."""
    return AgentState(
        question=question,
        route="complex",
        sub_questions=[question],
        pending_queries=[question],
        passages=[],
        retained_passages=[],
        loops_done=0,
        next_step="",
        short_answer="",
        explanation="",
        cited_doc_ids=[],
        raw_answer="",
        trace=[],
    )
