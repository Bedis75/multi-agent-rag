"""B0: Claude answers from its own knowledge, with no retrieval."""

from src.answer_format import parse_answer
from src.llm_client import call_claude
from src.record import build_record
from src.trace import make_step

LLM_ONLY_PROMPT = """You answer questions about news events, using only your own knowledge.

Rules:
- If you do not know the answer, the short answer must be exactly: Insufficient information
- The short answer is a few words: a name, a number, a date, Yes or No, or Insufficient information.

Reply in exactly this format:
ANSWER: <short answer>
EXPLANATION: <one to three sentences>"""


def answer_b0(question: str, resources: dict, config: dict) -> dict:
    """Run B0 for one question: a single Claude call, no passages."""
    llm_result = call_claude(LLM_ONLY_PROMPT, f"Question: {question}", config["llm"]["effort"]["baseline_answer"], config)
    parsed = parse_answer(llm_result["text"])
    step = make_step("write_llm_only_answer", {"question": question}, parsed, llm_result["duration_seconds"], llm_result)
    return build_record("b0", question, [], parsed, llm_result["text"], [step])
