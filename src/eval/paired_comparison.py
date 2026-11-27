"""Paired comparison of two systems on the same questions, with an exact sign test.

Example: python -m src.eval.paired_comparison --run-name first-100 --system-a b2 --system-b multi_agent
"""

import argparse
import csv
from math import comb

from src.config import load_config, project_path
from src.jsonl_files import read_jsonl


def sign_test_p_value(wins_a: int, wins_b: int) -> float:
    """Exact two-sided sign test: chance of a split this uneven if both systems were equally good."""
    total = wins_a + wins_b
    if total == 0:
        return 1.0
    smaller = min(wins_a, wins_b)
    one_side = sum(comb(total, count) for count in range(smaller + 1)) / 2 ** total
    return min(1.0, 2 * one_side)


def compare_group(question_ids: list[str], scores_a: dict, scores_b: dict) -> dict:
    """Count questions only A gets right, only B gets right, both, neither; add the sign test."""
    only_a = sum(1 for qid in question_ids if scores_a[qid]["correct"] and not scores_b[qid]["correct"])
    only_b = sum(1 for qid in question_ids if scores_b[qid]["correct"] and not scores_a[qid]["correct"])
    both = sum(1 for qid in question_ids if scores_a[qid]["correct"] and scores_b[qid]["correct"])
    return {
        "n": len(question_ids),
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "both_correct": both,
        "neither_correct": len(question_ids) - only_a - only_b - both,
        "sign_test_p_value": round(sign_test_p_value(only_a, only_b), 6),
    }


def compare_systems(run_name: str, collection: str, system_a: str, system_b: str) -> list[dict]:
    """Compare two systems of a run per query type and overall; save the table in results/."""
    config = load_config()
    results_dir = project_path(config["paths"]["results_dir"])
    scores_dir = results_dir / "runs" / run_name / "scores"
    scores_a = {row["question_id"]: row for row in read_jsonl(scores_dir / f"{collection}_{system_a}.jsonl")}
    scores_b = {row["question_id"]: row for row in read_jsonl(scores_dir / f"{collection}_{system_b}.jsonl")}
    question_types = sorted({row["question_type"] for row in scores_a.values()}) + ["all"]
    rows = []
    for question_type in question_types:
        ids = [qid for qid, row in scores_a.items() if question_type in ("all", row["question_type"])]
        header = {"run_name": run_name, "collection": collection, "system_a": system_a, "system_b": system_b,
                  "question_type": question_type}
        rows.append({**header, **compare_group(ids, scores_a, scores_b)})
    output_path = results_dir / f"paired_{run_name}_{collection}_{system_a}_vs_{system_b}.csv"
    with open(output_path, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output_path.name}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paired comparison of two systems.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--collection", default="multihop")
    parser.add_argument("--system-a", default="b2")
    parser.add_argument("--system-b", default="multi_agent")
    arguments = parser.parse_args()
    compare_systems(arguments.run_name, arguments.collection, arguments.system_a, arguments.system_b)
