"""Query agent: splits a complex question into sub-questions that can each be searched on their own."""

from src.agents.state import AgentState
from src.json_reply import parse_json_reply
from src.llm_client import call_claude
from src.trace import make_step

QUERY_PROMPT = """You prepare searches for a search assistant over a collection of news articles.

Split the question into at most {max_sub_questions} sub-questions. Each sub-question must:
- ask for one piece of information needed to answer the question;
- make sense on its own: repeat the names, sources and dates it needs, never write "it" or "the first one";
- keep the exact names of people, companies, events and news sources from the question.
If the question only needs one search, return it unchanged as the single sub-question.

Reply with JSON only: {{"sub_questions": ["...", "..."]}}"""


def read_sub_questions(reply_text: str, question: str, max_sub_questions: int) -> list[str]:
    """Return the sub-questions in the reply, or the question itself if the reply is unusable."""
    reply = parse_json_reply(reply_text) or {}
    sub_questions = []
    for sub_question in reply.get("sub_questions", []):
        if isinstance(sub_question, str) and sub_question.strip():
            sub_questions.append(sub_question.strip())
    return sub_questions[:max_sub_questions] or [question]


def split_question(state: AgentState, settings: dict) -> dict:
    """Ask Claude to split the question; the sub-questions become the queries to search."""
    max_sub_questions = settings["agents"]["max_sub_questions"]
    prompt = QUERY_PROMPT.format(max_sub_questions=max_sub_questions)
    llm_result = call_claude(prompt, f"Question: {state['question']}", settings["llm"]["effort"]["query"], settings)
    sub_questions = read_sub_questions(llm_result["text"], state["question"], max_sub_questions)
    step_output = {"sub_questions": sub_questions}
    step = make_step("query_agent", {"question": state["question"]}, step_output, llm_result["duration_seconds"], llm_result)
    return {"sub_questions": sub_questions, "pending_queries": sub_questions, "trace": state["trace"] + [step]}
