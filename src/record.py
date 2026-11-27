"""Build the per-question output record that every system returns and the evaluation reads."""

from src.trace import passages_for_record, summarize_cost


def build_record(system_name: str, question: str, passages: list[dict], parsed_answer: dict, raw_text: str, trace: list[dict]) -> dict:
    """Gather the answer, the passages used, the trace and the cost of one question."""
    retrieved_doc_ids = []
    for passage in passages:
        if passage["doc_id"] not in retrieved_doc_ids:
            retrieved_doc_ids.append(passage["doc_id"])
    return {
        "system": system_name,
        "question": question,
        "short_answer": parsed_answer["short_answer"],
        "explanation": parsed_answer["explanation"],
        "cited_doc_ids": parsed_answer["cited_doc_ids"],
        "raw_answer": raw_text,
        "retrieved_doc_ids": retrieved_doc_ids,
        "candidate_doc_ids": retrieved_doc_ids,
        "passages": passages_for_record(passages),
        **summarize_cost(trace),
        "trace": trace,
    }
