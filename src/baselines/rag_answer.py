"""The single generation call shared by B1 and B2: answer from the passages, with citations."""

from src.answer_format import format_passages, parse_answer
from src.llm_client import call_claude
from src.trace import make_step

RAG_ANSWER_PROMPT = """You answer questions about a collection of news articles, using only the passages provided.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each claim, cite the document it comes from with its id in square brackets, for example [mh-012].
- If the passages do not contain the information needed, the short answer must be exactly: Insufficient information
- The short answer is a few words: a name, a number, a date, Yes or No, or Insufficient information.

Reply in exactly this format:
ANSWER: <short answer>
EXPLANATION: <one to four sentences, each claim followed by its [doc_id]>"""


def write_rag_answer(question: str, passages: list[dict], config: dict) -> tuple[dict, str, dict]:
    """Ask Claude once to answer from the passages; return the parsed answer, raw text and trace step."""
    user_message = f"Passages:\n\n{format_passages(passages)}\n\nQuestion: {question}"
    llm_result = call_claude(RAG_ANSWER_PROMPT, user_message, config["llm"]["effort"]["baseline_answer"], config)
    parsed = parse_answer(llm_result["text"])
    step_input = {"question": question, "passage_count": len(passages)}
    step = make_step("write_rag_answer", step_input, parsed, llm_result["duration_seconds"], llm_result)
    return parsed, llm_result["text"], step
