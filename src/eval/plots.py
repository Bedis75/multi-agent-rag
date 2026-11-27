"""Plots of one run: accuracy per system and query type, and accuracy versus cost."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Draw to files only, no window.
import matplotlib.pyplot as plt  # noqa: E402

SYSTEM_ORDER = ["b0", "b1", "b2", "multi_agent", "ma_no_router", "ma_no_query", "ma_no_grader"]


def rows_of_run(rows: list[dict], run_name: str, collection: str) -> list[dict]:
    """Keep the summary rows of one run and one collection."""
    return [row for row in rows if row["run_name"] == run_name and row["collection"] == collection]


def systems_in(rows: list[dict]) -> list[str]:
    """Return the systems present in the rows, in the usual order."""
    present = {row["system"] for row in rows}
    return [system for system in SYSTEM_ORDER if system in present]


def accuracy_of(rows: list[dict], system: str, question_type: str) -> float:
    """Accuracy of one system on one query type, 0.0 if that row is missing."""
    for row in rows:
        if row["system"] == system and row["question_type"] == question_type and row["accuracy"] is not None:
            return row["accuracy"]
    return 0.0


def plot_accuracy_by_type(rows: list[dict], output_path: Path) -> None:
    """Grouped bars: one group per query type, one bar per system."""
    systems = systems_in(rows)
    question_types = sorted({row["question_type"] for row in rows if row["question_type"] != "all"}) + ["all"]
    bar_width = 0.8 / len(systems)
    figure, axis = plt.subplots(figsize=(10, 4))
    for index, system in enumerate(systems):
        accuracies = [accuracy_of(rows, system, question_type) for question_type in question_types]
        positions = [group + index * bar_width for group in range(len(question_types))]
        axis.bar(positions, accuracies, width=bar_width, label=system)
    axis.set_xticks([group + 0.4 - bar_width / 2 for group in range(len(question_types))], question_types)
    axis.set_ylabel("answer accuracy")
    axis.set_ylim(0, 1)
    axis.legend(ncol=len(systems), fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_accuracy_versus_cost(rows: list[dict], output_path: Path) -> None:
    """Two scatter plots of overall accuracy: against LLM calls and against latency per question."""
    overall = [row for row in rows if row["question_type"] == "all"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, cost_column, label in [(axes[0], "llm_calls", "LLM calls per question"),
                                     (axes[1], "latency_seconds", "latency per question (s)")]:
        for row in overall:
            axis.scatter(row[cost_column], row["accuracy"])
            axis.annotate(row["system"], (row[cost_column], row["accuracy"]), textcoords="offset points", xytext=(5, 5))
        axis.set_xlabel(label)
        axis.set_ylabel("answer accuracy (all types)")
        axis.set_ylim(0, 1)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
