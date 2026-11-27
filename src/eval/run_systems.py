"""Run systems on a question set and save one raw output line per question in results/runs/.

Example: python -m src.eval.run_systems --collection multihop --systems b0 b1 b2 --limit 10 --run-name smoke
"""

import argparse
from pathlib import Path

from src.agents.graph import (
    answer_multi_agent,
    answer_without_grader,
    answer_without_query_agent,
    answer_without_router,
)
from src.baselines.b0_llm_only import answer_b0
from src.baselines.b1_naive_rag import answer_b1
from src.baselines.b2_hybrid_rerank import answer_b2
from src.config import load_config, project_path
from src.jsonl_files import append_jsonl, read_jsonl, write_jsonl
from src.retrieval.retriever import load_retrieval_resources

SYSTEMS = {
    "b0": answer_b0,
    "b1": answer_b1,
    "b2": answer_b2,
    "multi_agent": answer_multi_agent,
    "ma_no_router": answer_without_router,
    "ma_no_query": answer_without_query_agent,
    "ma_no_grader": answer_without_grader,
}
# Maximum calls per question. Agents: router 1 + query 1 + grader (1 + max loops) + answer 1, minus removed agents.
LLM_CALLS_PER_QUESTION = {
    "b0": 1, "b1": 1, "b2": 1,
    "multi_agent": 5, "ma_no_router": 4, "ma_no_query": 4, "ma_no_grader": 3,
}
QUESTION_FILES = {"multihop": "questions_multihop.jsonl", "bbc": "questions_bbc.jsonl"}


def load_questions(collection: str, config: dict) -> list[dict]:
    """Read the validated question file of a collection (never the BBC draft)."""
    return read_jsonl(project_path(config["paths"]["eval_dir"]) / QUESTION_FILES[collection])


def question_order_key(question: dict) -> tuple:
    """Sort key that alternates question types, so a short prefix stays stratified."""
    return (question.get("rank_in_type", 0), question["question_type"])


def select_questions(questions: list[dict], limit: int | None) -> list[dict]:
    """Keep the first `limit` questions in the alternating-type order (all if limit is None)."""
    ordered = sorted(questions, key=question_order_key)
    return ordered if limit is None else ordered[:limit]


def output_path(run_name: str, collection: str, system: str, config: dict) -> Path:
    """Return the raw output file of one system in one run."""
    return project_path(config["paths"]["results_dir"]) / "runs" / run_name / f"{collection}_{system}.jsonl"


def trace_path(run_name: str, collection: str, system: str, question_id: str, config: dict) -> Path:
    """Return the JSONL trace file of one question (one line per pipeline step)."""
    run_dir = project_path(config["paths"]["results_dir"]) / "runs" / run_name
    return run_dir / "traces" / f"{collection}_{system}" / f"{question_id}.jsonl"


def answered_question_ids(path: Path) -> set:
    """Return the ids already saved in an output file, so an interrupted run resumes."""
    if not path.exists():
        return set()
    return {row["question_id"] for row in read_jsonl(path)}


def print_estimate(systems: list[str], question_count: int, config: dict) -> None:
    """Print the maximum number of LLM calls and the expected duration before starting."""
    calls = sum(LLM_CALLS_PER_QUESTION[system] for system in systems) * question_count
    seconds_per_call = max(60 / config["llm"]["requests_per_minute"], config["llm"]["estimated_seconds_per_call"])
    minutes = calls * seconds_per_call / 60
    print(f"Estimate: up to {calls} LLM calls, about {minutes:.0f} minutes (cached calls are free and instant)")


def run_system(system: str, questions: list[dict], resources: dict, run_name: str, config: dict) -> None:
    """Answer every question with one system and append each record to its output file."""
    path = output_path(run_name, resources["corpus_name"], system, config)
    done = answered_question_ids(path)
    for number, question in enumerate(questions, start=1):
        if question["question_id"] in done:
            continue
        record = SYSTEMS[system](question["question"], resources, config)
        record.update({
            "run_name": run_name,
            "collection": resources["corpus_name"],
            "question_id": question["question_id"],
            "question_type": question["question_type"],
            "gold_answer": question["answer"],
            "evidence_doc_ids": question["evidence_doc_ids"],
        })
        append_jsonl(record, path)
        write_jsonl(record["trace"], trace_path(run_name, resources["corpus_name"], system, question["question_id"], config))
        print(f"  [{system}] {number}/{len(questions)} {question['question_id']}: {record['short_answer'][:60]}")


def run_evaluation(collection: str, systems: list[str], limit: int | None, run_name: str, dry_run: bool = False) -> None:
    """Load the questions and resources once, then run each system in turn (dry run: estimate only)."""
    config = load_config()
    questions = select_questions(load_questions(collection, config), limit)
    print(f"{len(questions)} questions from {collection}, systems: {', '.join(systems)}")
    print_estimate(systems, len(questions), config)
    if dry_run:
        return
    resources = load_retrieval_resources(collection, config)
    for system in systems:
        run_system(system, questions, resources, run_name, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG systems on a question set.")
    parser.add_argument("--collection", choices=list(QUESTION_FILES), default="multihop")
    parser.add_argument("--systems", nargs="+", choices=list(SYSTEMS), default=list(SYSTEMS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--dry-run", action="store_true", help="only print the estimate")
    arguments = parser.parse_args()
    run_evaluation(arguments.collection, arguments.systems, arguments.limit, arguments.run_name, arguments.dry_run)
