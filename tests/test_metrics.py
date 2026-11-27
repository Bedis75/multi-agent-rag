"""Tests for answer matching, retrieval metrics and the summary aggregation."""

import pytest

from src.eval.answer_matching import is_abstention, match_answer, normalize_answer
from src.eval.paired_comparison import sign_test_p_value
from src.eval.retrieval_metrics import citation_accuracy, hit_at_k, recall_at_k, reciprocal_rank
from src.eval.summarize import build_summary_rows, mean_of


def test_normalize_answer_drops_case_punctuation_and_articles() -> None:
    assert normalize_answer("  The Sam Bankman-Fried! ") == "sam bankman fried"


@pytest.mark.parametrize("predicted, gold, expected", [
    ("No", "no", True),
    ("Yes.", "no", False),
    ("True", "Yes", True),
    ("Insufficient information", "Insufficient information.", True),
    ("Insufficient information", "Google", False),
    ("Google", "Insufficient information.", False),
    ("Sam Bankman-Fried (SBF)", "Sam Bankman-Fried", True),
    ("Consistent", "Consistent", True),
    ("Yes", "Consistent", None),
    ("Alphabet", "Google", None),
])
def test_match_answer(predicted: str, gold: str, expected: bool | None) -> None:
    assert match_answer(predicted, gold) is expected


def test_is_abstention() -> None:
    assert is_abstention("ANSWER: insufficient information.") and not is_abstention("Valve")


def test_retrieval_metrics() -> None:
    ranked = ["mh-1", "mh-2", "mh-3", "mh-4"]
    assert hit_at_k(ranked, ["mh-3"], k=2) == 0.0 and hit_at_k(ranked, ["mh-3"], k=3) == 1.0
    assert recall_at_k(ranked, ["mh-2", "mh-9"], k=4) == 0.5
    assert reciprocal_rank(ranked, ["mh-9", "mh-3"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["mh-9"]) == 0.0


def test_citation_accuracy() -> None:
    assert citation_accuracy(["mh-1", "mh-5"], ["mh-1", "mh-2"]) == 0.5
    assert citation_accuracy([], ["mh-1"]) is None


def test_sign_test_p_value() -> None:
    assert sign_test_p_value(15, 1) == pytest.approx(2 * 17 / 2 ** 16)
    assert sign_test_p_value(3, 3) == 1.0 and sign_test_p_value(0, 0) == 1.0


def test_mean_of_ignores_none_and_counts_booleans() -> None:
    assert mean_of([True, False, None, True]) == pytest.approx(0.6667, abs=1e-4)
    assert mean_of([None]) is None


def make_score(question_type: str, correct: bool, abstained: bool) -> dict:
    """Build a minimal per-question score for the tests."""
    return {"run_name": "r", "collection": "multihop", "system": "b2", "question_type": question_type,
            "correct": correct, "judged": False, "abstained": abstained, "hit_at_k": None, "recall_at_k": None,
            "reciprocal_rank": None, "citation_accuracy": None, "faithfulness": None,
            "llm_calls": 1, "input_tokens": 10, "output_tokens": 2, "latency_seconds": 1.0}


def test_build_summary_rows_adds_an_all_row_and_abstention_rates() -> None:
    scores = [make_score("null", True, True), make_score("null", False, False), make_score("inference", True, False)]
    rows = {row["question_type"]: row for row in build_summary_rows(scores)}
    assert rows["all"]["n"] == 3 and rows["all"]["accuracy"] == pytest.approx(0.6667, abs=1e-4)
    assert rows["null"]["abstention_rate_on_null"] == 0.5
    assert rows["inference"]["false_abstention_rate"] == 0.0
