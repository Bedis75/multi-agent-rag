"""Router agent: decides whether a question is simple (B2 path) or complex (full agent pipeline)."""

from src.agents.state import AgentState
from src.json_reply import parse_json_reply
from src.llm_client import call_claude
from src.trace import make_step

ROUTER_PROMPT = """You route questions for a search assistant over a collection of news articles.

A question is "simple" if one search can find everything needed: it asks for one fact from one article.
A question is "complex" if it needs facts from several articles: it compares sources, links two events,
asks whether reports agree or changed over time, or names several sources or dates.

Reply with JSON only: {"route": "simple" or "complex", "reason": "<one short sentence>"}"""


def classify_question(state: AgentState, settings: dict) -> dict:
    """Ask Claude whether the question is simple or complex; unreadable replies count as complex."""
    llm_result = call_claude(ROUTER_PROMPT, f"Question: {state['question']}", settings["llm"]["effort"]["router"], settings)
    reply = parse_json_reply(llm_result["text"]) or {}
    route = "simple" if reply.get("route") == "simple" else "complex"
    step_output = {"route": route, "reason": reply.get("reason", "")}
    step = make_step("router_agent", {"question": state["question"]}, step_output, llm_result["duration_seconds"], llm_result)
    return {"route": route, "trace": state["trace"] + [step]}
