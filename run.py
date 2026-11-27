"""Simple commands for the whole project. Run with the project's virtual environment:

python run.py index                     prepare both corpora, build the indexes, draw the benchmark sample
python run.py eval-smoke                4 systems on 10 MultiHop questions, then scores, summary and plots
python run.py eval-full [run name]      all 7 systems on the 200 MultiHop questions (and BBC if validated); asks first
python run.py app                       start the Streamlit prototype
python run.py results [run name]        rewrite the README results tables from results/summary.csv
"""

import subprocess
import sys
from pathlib import Path

MAIN_SYSTEMS = ["b0", "b1", "b2", "multi_agent"]
ALL_SYSTEMS = MAIN_SYSTEMS + ["ma_no_router", "ma_no_query", "ma_no_grader"]
SMOKE_QUESTIONS = "10"
BBC_QUESTIONS_FILE = Path("eval/questions_bbc.jsonl")


def run_module(module: str, arguments: list[str]) -> None:
    """Run `python -m module arguments` with this same Python; stop if it fails."""
    subprocess.run([sys.executable, "-m", module] + arguments, check=True)


def build_index() -> None:
    """Prepare both corpora, build the dense and BM25 indexes, and draw the benchmark sample."""
    run_module("src.build_index", [])
    run_module("src.eval.sample_questions", [])


def evaluate_collection(collection: str, systems: list[str], run_name: str, limit: list[str]) -> None:
    """Run the systems on one collection, then score, summarise, plot and compare B2 with the agents."""
    run_module("src.eval.run_systems", ["--collection", collection, "--systems", *systems, "--run-name", run_name, *limit])
    run_module("src.eval.evaluate", ["--run-name", run_name, "--collection", collection])
    run_module("src.eval.paired_comparison", ["--run-name", run_name, "--collection", collection])


def evaluate_smoke() -> None:
    """Quick end-to-end check on 10 MultiHop questions."""
    evaluate_collection("multihop", MAIN_SYSTEMS, "smoke", ["--limit", SMOKE_QUESTIONS])


def evaluate_full(run_name: str) -> None:
    """Print the call estimate, ask for confirmation, then evaluate every system on every question set."""
    collections = ["multihop"] + (["bbc"] if BBC_QUESTIONS_FILE.exists() else [])
    for collection in collections:
        estimate = ["--collection", collection, "--systems", *ALL_SYSTEMS, "--run-name", run_name, "--dry-run"]
        run_module("src.eval.run_systems", estimate)
    if input("Start the full evaluation? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        return
    for collection in collections:
        evaluate_collection(collection, ALL_SYSTEMS, run_name, [])


def start_app() -> None:
    """Start the Streamlit prototype."""
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"], check=True)


def main() -> None:
    """Read the command from the command line and run it."""
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    run_name = sys.argv[2] if len(sys.argv) > 2 else ""
    if command == "index":
        build_index()
    elif command == "eval-smoke":
        evaluate_smoke()
    elif command == "eval-full":
        evaluate_full(run_name or "full-1")
    elif command == "app":
        start_app()
    elif command == "results":
        run_module("src.eval.results_table", ["--run-name", run_name or "first-100"])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
