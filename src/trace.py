"""Record each step of a pipeline (input, output, tokens, duration) and sum up its cost."""


def make_step(name: str, step_input: dict, step_output: dict, duration_seconds: float, llm_result: dict | None = None) -> dict:
    """Build one trace entry; LLM steps also carry their token counts."""
    step = {
        "step": name,
        "input": step_input,
        "output": step_output,
        "duration_seconds": round(duration_seconds, 3),
        "llm_call": llm_result is not None,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    if llm_result is not None:
        step["input_tokens"] = llm_result["input_tokens"]
        step["output_tokens"] = llm_result["output_tokens"]
        step["from_cache"] = llm_result["from_cache"]
    return step


def summarize_cost(trace: list[dict]) -> dict:
    """Count LLM calls, tokens and total latency over all the steps of one question."""
    return {
        "llm_calls": sum(1 for step in trace if step["llm_call"]),
        "input_tokens": sum(step["input_tokens"] for step in trace),
        "output_tokens": sum(step["output_tokens"] for step in trace),
        "latency_seconds": round(sum(step["duration_seconds"] for step in trace), 3),
    }


def passages_for_record(passages: list[dict]) -> list[dict]:
    """Keep the passage fields the evaluation needs (the judge reads the text and its source and date)."""
    kept = []
    for passage in passages:
        kept.append({
            "chunk_id": passage["chunk_id"],
            "doc_id": passage["doc_id"],
            "title": passage["title"],
            "source": passage["source"],
            "date": passage["date"],
            "score": passage["score"],
            "text": passage["text"],
        })
    return kept
