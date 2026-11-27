"""LLM judge with fixed prompts: answer correctness (only when matching cannot decide) and faithfulness."""

from src.answer_format import format_passages
from src.json_reply import parse_json_reply
from src.llm_client import call_claude

ANSWER_JUDGE_PROMPT = """You grade answers to questions about news articles.
Compare the predicted answer with the reference answer. The predicted answer is correct if it means
the same thing as the reference answer (wording, spelling and level of detail may differ).
It is wrong if it contradicts the reference, answers a different question, or says the information is missing.

Reply with JSON only: {"correct": true or false, "reason": "<one short sentence>"}"""

FAITHFULNESS_JUDGE_PROMPT = """You check whether an answer is supported by its cited sources.
Split the answer into its individual factual claims. For each claim, decide whether the passages
state it or directly imply it. A claim not supported by the passages is unsupported, even if it is true.

Reply with JSON only: {"claims": [{"claim": "...", "supported": true or false}]}"""


def judge_answer(question: str, predicted: str, gold: str, config: dict) -> dict:
    """Ask the judge whether the predicted answer means the same as the reference answer."""
    user_message = f"Question: {question}\nReference answer: {gold}\nPredicted answer: {predicted}"
    llm_result = call_claude(ANSWER_JUDGE_PROMPT, user_message, config["llm"]["effort"]["judge"], config)
    reply = parse_json_reply(llm_result["text"]) or {}
    return {"correct": reply.get("correct") is True, "reason": reply.get("reason", ""), "raw": llm_result["text"]}


def cited_passages(record: dict) -> list[dict]:
    """Return the passages of the record that belong to a cited document."""
    passages = []
    for passage in record["passages"]:
        if passage["doc_id"] in record["cited_doc_ids"]:
            passages.append(passage)
    return passages


def judge_faithfulness(record: dict, config: dict) -> dict:
    """Ask the judge which claims of the explanation the cited passages support."""
    passages = cited_passages(record)
    user_message = f"Cited passages:\n\n{format_passages(passages) or '(none)'}\n\nAnswer: {record['explanation']}"
    llm_result = call_claude(FAITHFULNESS_JUDGE_PROMPT, user_message, config["llm"]["effort"]["judge"], config)
    reply = parse_json_reply(llm_result["text"]) or {}
    claims = [claim for claim in reply.get("claims", []) if isinstance(claim, dict)]
    supported = [claim for claim in claims if claim.get("supported") is True]
    score = len(supported) / len(claims) if claims else None
    return {"faithfulness": score, "claims": claims, "raw": llm_result["text"]}
