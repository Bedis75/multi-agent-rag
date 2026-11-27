"""Tests for the stratified benchmark sample."""

from src.eval.sample_questions import convert_query, sample_per_type


def make_question(index: int, question_type: str) -> dict:
    """Build a minimal question for the tests."""
    return {"question_id": f"q{index}", "question_type": question_type}


def test_sample_per_type_is_stratified_and_reproducible() -> None:
    questions = [make_question(index, "inference") for index in range(20)]
    questions += [make_question(index + 20, "null") for index in range(20)]
    first = sample_per_type(questions, per_type=5, seed=7)
    second = sample_per_type(questions, per_type=5, seed=7)
    assert first == second
    assert sum(question["question_type"] == "null" for question in first) == 5
    assert sum(question["question_type"] == "inference" for question in first) == 5


def test_convert_query_maps_evidence_urls_to_doc_ids() -> None:
    raw = {
        "query": "Q?", "answer": "Yes", "question_type": "comparison_query",
        "evidence_list": [{"url": "u1", "fact": "f1"}, {"url": "u1", "fact": "f2"}, {"url": "u2", "fact": "f3"}],
    }
    question = convert_query(3, raw, {"u1": "mh-001", "u2": "mh-002"})
    assert question["question_id"] == "mhq-0003"
    assert question["question_type"] == "comparison"
    assert question["evidence_doc_ids"] == ["mh-001", "mh-002"]
