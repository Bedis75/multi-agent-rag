"""Grader agent: keeps the relevant passages, judges if they are enough, and may ask for one more search."""

from src.agents.state import AgentState
from src.answer_format import format_passage
from src.json_reply import parse_json_reply
from src.llm_client import call_claude
from src.trace import make_step

GRADER_PROMPT = """You check the evidence found by a search assistant over a collection of news articles.

Read the question and the numbered passages, then:
1. List the numbers of the passages that contain information useful to answer the question.
2. Decide whether those passages are sufficient to answer the question completely.
3. If they are not sufficient, write one new search query for the missing information
   (keep exact names, sources and dates). Otherwise leave new_query empty.

Reply with JSON only:
{"relevant_passages": [1, 4], "sufficient": true or false, "missing": "<what is missing, or empty>", "new_query": "<query or empty>"}"""


def format_numbered_passages(passages: list[dict]) -> str:
    """Write the passages with a number before each, so the grader can refer to them."""
    blocks = [f"Passage {number}: {format_passage(passage)}" for number, passage in enumerate(passages, start=1)]
    return "\n\n".join(blocks)


def read_relevant_passages(reply: dict, passages: list[dict]) -> list[dict]:
    """Return the passages whose numbers the grader listed, ignoring numbers out of range."""
    retained = []
    for number in reply.get("relevant_passages", []):
        if isinstance(number, int) and 1 <= number <= len(passages) and passages[number - 1] not in retained:
            retained.append(passages[number - 1])
    return retained


def choose_next_step(reply: dict, loops_done: int, max_loops: int) -> str:
    """Search again only if evidence is missing, a new query was given, and loops remain."""
    wants_more = not reply.get("sufficient", True) and bool(str(reply.get("new_query", "")).strip())
    return "retrieve" if wants_more and loops_done < max_loops else "answer"


def grade_evidence(state: AgentState, settings: dict) -> dict:
    """Ask Claude to grade the passages; an unreadable reply keeps every passage and goes to the answer."""
    user_message = f"Question: {state['question']}\n\nPassages:\n\n{format_numbered_passages(state['passages'])}"
    llm_result = call_claude(GRADER_PROMPT, user_message, settings["llm"]["effort"]["grader"], settings)
    reply = parse_json_reply(llm_result["text"])
    if reply is None:
        reply = {"relevant_passages": list(range(1, len(state["passages"]) + 1)), "sufficient": True}
    retained = read_relevant_passages(reply, state["passages"])
    next_step = choose_next_step(reply, state["loops_done"], settings["agents"]["max_grader_loops"])
    step_output = {**reply, "retained_chunk_ids": [passage["chunk_id"] for passage in retained], "next_step": next_step}
    step = make_step("grader_agent", {"passage_count": len(state["passages"])}, step_output, llm_result["duration_seconds"], llm_result)
    update = {"retained_passages": retained, "next_step": next_step, "trace": state["trace"] + [step]}
    if next_step == "retrieve":
        update["pending_queries"] = [str(reply["new_query"]).strip()]
        update["loops_done"] = state["loops_done"] + 1
    return update
