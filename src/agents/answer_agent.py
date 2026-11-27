"""Answer agent: writes the final answer from the retained passages only, citing [doc_id] for each claim."""

from src.agents.state import AgentState
from src.answer_format import format_passages, parse_answer
from src.llm_client import call_claude
from src.trace import make_step

# Same rules as the B2 answer prompt (src/baselines/rag_answer.py), so a gain comes from the evidence the agents select.
ANSWER_PROMPT = """You answer questions about a collection of news articles, using only the passages provided.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each claim, cite the document it comes from with its id in square brackets, for example [mh-012].
- If the passages do not contain the information needed, the short answer must be exactly: Insufficient information
- The short answer is a few words: a name, a number, a date, Yes or No, or Insufficient information.

Reply in exactly this format:
ANSWER: <short answer>
EXPLANATION: <one to four sentences, each claim followed by its [doc_id]>"""


def write_answer(state: AgentState, settings: dict) -> dict:
    """Ask Claude to answer the original question from the retained passages."""
    passages = state["retained_passages"]
    user_message = f"Passages:\n\n{format_passages(passages)}\n\nQuestion: {state['question']}"
    llm_result = call_claude(ANSWER_PROMPT, user_message, settings["llm"]["effort"]["answer"], settings)
    parsed = parse_answer(llm_result["text"])
    step_input = {"question": state["question"], "passage_count": len(passages)}
    step = make_step("answer_agent", step_input, parsed, llm_result["duration_seconds"], llm_result)
    return {
        "short_answer": parsed["short_answer"],
        "explanation": parsed["explanation"],
        "cited_doc_ids": parsed["cited_doc_ids"],
        "raw_answer": llm_result["text"],
        "trace": state["trace"] + [step],
    }
