"""Entry point: score one run, rebuild results/summary.csv from all runs, and draw the run's plots.

Example: python -m src.eval.evaluate --run-name first-100 --collection multihop
"""

import argparse

from src.config import load_config, project_path
from src.eval.plots import plot_accuracy_by_type, plot_accuracy_versus_cost, rows_of_run
from src.eval.score_run import score_run
from src.eval.summarize import build_summary_rows, read_all_scores, write_summary_csv


def evaluate_run(run_name: str, collection: str) -> list[dict]:
    """Score the run, write the summary CSV and the plots, and return the run's summary rows."""
    config = load_config()
    results_dir = project_path(config["paths"]["results_dir"])
    score_run(run_name, collection, config)
    summary_rows = build_summary_rows(read_all_scores(config))
    write_summary_csv(summary_rows, results_dir / "summary.csv")
    run_rows = rows_of_run(summary_rows, run_name, collection)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy_by_type(run_rows, plots_dir / f"{run_name}_{collection}_accuracy_by_type.png")
    plot_accuracy_versus_cost(run_rows, plots_dir / f"{run_name}_{collection}_accuracy_vs_cost.png")
    print(f"Wrote results/summary.csv and the plots in results/plots/ for run '{run_name}'")
    return run_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score a run and summarise all runs.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--collection", default="multihop")
    arguments = parser.parse_args()
    evaluate_run(arguments.run_name, arguments.collection)
