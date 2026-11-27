"""Aggregate per-question scores into results/summary.csv (one row per run, collection, system, query type)."""

import csv
from pathlib import Path

from src.config import project_path
from src.jsonl_files import read_jsonl

GROUP_FIELDS = ["run_name", "collection", "system", "question_type"]
MEAN_FIELDS = {
    "accuracy": "correct",
    "judged_share": "judged",
    "hit_at_k": "hit_at_k",
    "recall_at_k": "recall_at_k",
    "mrr": "reciprocal_rank",
    "citation_accuracy": "citation_accuracy",
    "faithfulness": "faithfulness",
    "llm_calls": "llm_calls",
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "latency_seconds": "latency_seconds",
}
SUMMARY_COLUMNS = GROUP_FIELDS + ["n", "abstention_rate_on_null", "false_abstention_rate"] + list(MEAN_FIELDS)


def mean_of(values: list) -> float | None:
    """Mean of the values that are not None (booleans count as 0 or 1), or None if there are none."""
    present = [float(value) for value in values if value is not None]
    return round(sum(present) / len(present), 4) if present else None


def summarize_group(scores: list[dict]) -> dict:
    """Compute the summary metrics of one group of per-question scores."""
    null_scores = [score for score in scores if score["question_type"] == "null"]
    answerable = [score for score in scores if score["question_type"] != "null"]
    row = {
        "n": len(scores),
        "abstention_rate_on_null": mean_of([score["abstained"] for score in null_scores]),
        "false_abstention_rate": mean_of([score["abstained"] for score in answerable]),
    }
    for column, field in MEAN_FIELDS.items():
        row[column] = mean_of([score[field] for score in scores])
    return row


def group_scores(scores: list[dict]) -> dict:
    """Group scores by (run, collection, system, question type), plus an 'all' type per system."""
    groups = {}
    for score in scores:
        for question_type in [score["question_type"], "all"]:
            key = (score["run_name"], score["collection"], score["system"], question_type)
            groups.setdefault(key, []).append(score)
    return groups


def build_summary_rows(scores: list[dict]) -> list[dict]:
    """Turn per-question scores into summary rows, sorted by their group key."""
    rows = []
    for key, group in sorted(group_scores(scores).items()):
        rows.append({**dict(zip(GROUP_FIELDS, key)), **summarize_group(group)})
    return rows


def read_all_scores(config: dict) -> list[dict]:
    """Read every scores file of every run in results/runs/."""
    runs_dir = project_path(config["paths"]["results_dir"]) / "runs"
    scores = []
    for path in sorted(runs_dir.glob("*/scores/*.jsonl")):
        scores.extend(read_jsonl(path))
    return scores


def write_summary_csv(rows: list[dict], csv_path: Path) -> None:
    """Write the summary rows to a CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
