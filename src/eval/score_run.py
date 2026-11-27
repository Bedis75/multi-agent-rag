"""Score every raw output of a run; save per-question scores and the judge verdicts in the run folder."""

from pathlib import Path

from src.config import project_path
from src.eval.answer_matching import is_abstention, match_answer
from src.eval.judge import judge_answer, judge_faithfulness
from src.eval.retrieval_metrics import citation_accuracy, hit_at_k, recall_at_k, reciprocal_rank
from src.jsonl_files import read_jsonl, write_jsonl

COST_FIELDS = ["llm_calls", "input_tokens", "output_tokens", "latency_seconds"]


def needs_faithfulness(record: dict) -> bool:
    """Faithfulness applies to retrieval systems that gave an answer (not B0, not abstentions)."""
    return record["system"] != "b0" and not is_abstention(record["short_answer"]) and bool(record["explanation"])


def score_retrieval(record: dict, k: int) -> dict:
    """Hit@k, recall@k and reciprocal rank of the evidence documents (None when not applicable)."""
    evidence = record["evidence_doc_ids"]
    if record["system"] == "b0" or not evidence:
        return {"hit_at_k": None, "recall_at_k": None, "reciprocal_rank": None}
    ranked = record["candidate_doc_ids"]
    return {
        "hit_at_k": hit_at_k(ranked, evidence, k),
        "recall_at_k": recall_at_k(ranked, evidence, k),
        "reciprocal_rank": reciprocal_rank(ranked, evidence),
    }


def score_answer(record: dict, config: dict) -> tuple[bool, dict | None]:
    """Correct or not: normalised matching first, the LLM judge only when matching cannot decide."""
    matched = match_answer(record["short_answer"], record["gold_answer"])
    if matched is not None:
        return matched, None
    verdict = judge_answer(record["question"], record["short_answer"], record["gold_answer"], config)
    return verdict["correct"], verdict


def score_record(record: dict, config: dict) -> tuple[dict, dict]:
    """Compute all metrics of one question; return the scores and the judge verdicts used."""
    correct, answer_verdict = score_answer(record, config)
    faithfulness_verdict = judge_faithfulness(record, config) if needs_faithfulness(record) else None
    scores = {
        "run_name": record["run_name"], "collection": record["collection"], "system": record["system"],
        "question_id": record["question_id"], "question_type": record["question_type"],
        "correct": correct,
        "judged": answer_verdict is not None,
        "abstained": is_abstention(record["short_answer"]),
        "citation_accuracy": citation_accuracy(record["cited_doc_ids"], record["evidence_doc_ids"]),
        "faithfulness": faithfulness_verdict["faithfulness"] if faithfulness_verdict else None,
        **score_retrieval(record, config["evaluation"]["retrieval_k"]),
    }
    for field in COST_FIELDS:
        scores[field] = record[field]
    judgment = {"question_id": record["question_id"], "answer_verdict": answer_verdict, "faithfulness_verdict": faithfulness_verdict}
    return scores, judgment


def count_judge_calls(records: list[dict]) -> int:
    """Number of judge calls scoring will need (cached ones cost nothing)."""
    unmatched = [record for record in records if match_answer(record["short_answer"], record["gold_answer"]) is None]
    faithfulness = [record for record in records if needs_faithfulness(record)]
    return len(unmatched) + len(faithfulness)


def output_files(run_name: str, collection: str, config: dict) -> list[Path]:
    """Return the raw output files of one collection in one run."""
    run_dir = project_path(config["paths"]["results_dir"]) / "runs" / run_name
    return sorted(run_dir.glob(f"{collection}_*.jsonl"))


def score_run(run_name: str, collection: str, config: dict) -> list[dict]:
    """Score every system of a run, save scores/ and judgments/ next to the raw outputs, return all scores."""
    files = output_files(run_name, collection, config)
    records_by_file = {path: read_jsonl(path) for path in files}
    judge_calls = sum(count_judge_calls(records) for records in records_by_file.values())
    print(f"Scoring {len(files)} systems of run '{run_name}' ({collection}): up to {judge_calls} judge calls")
    all_scores = []
    for path, records in records_by_file.items():
        scored = [score_record(record, config) for record in records]
        scores = [pair[0] for pair in scored]
        write_jsonl(scores, path.parent / "scores" / path.name)
        write_jsonl([pair[1] for pair in scored], path.parent / "judgments" / path.name)
        all_scores.extend(scores)
    return all_scores
