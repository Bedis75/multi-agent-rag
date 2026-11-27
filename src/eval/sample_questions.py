"""Draw the fixed, stratified MultiHop-RAG benchmark sample (same number per query type).

Run with: python -m src.eval.sample_questions
"""

import json
import random

from src.config import load_config, project_path
from src.ingestion.load_multihop import load_multihop_articles
from src.jsonl_files import write_jsonl


def map_url_to_doc_id(articles: list[dict]) -> dict:
    """Build a lookup from article URL to our doc_id, used to translate the evidence lists."""
    url_to_doc_id = {}
    for article in articles:
        url_to_doc_id[article["url"]] = article["doc_id"]
    return url_to_doc_id


def convert_query(position: int, raw_query: dict, url_to_doc_id: dict) -> dict:
    """Turn one raw MultiHop-RAG query into our question format."""
    evidence_doc_ids = []
    for evidence in raw_query["evidence_list"]:
        doc_id = url_to_doc_id[evidence["url"]]
        if doc_id not in evidence_doc_ids:
            evidence_doc_ids.append(doc_id)
    return {
        "question_id": f"mhq-{position:04d}",
        "question": raw_query["query"],
        "answer": raw_query["answer"],
        "question_type": raw_query["question_type"].replace("_query", ""),
        "evidence_doc_ids": evidence_doc_ids,
        "evidence_facts": [evidence["fact"] for evidence in raw_query["evidence_list"]],
    }


def sample_per_type(questions: list[dict], per_type: int, seed: int) -> list[dict]:
    """Shuffle each query type with a fixed seed and keep the first per_type questions."""
    generator = random.Random(seed)
    question_types = sorted({question["question_type"] for question in questions})
    sample = []
    for question_type in question_types:
        of_this_type = [question for question in questions if question["question_type"] == question_type]
        generator.shuffle(of_this_type)
        for rank, question in enumerate(of_this_type[:per_type]):
            # rank_in_type lets later runs take a smaller stratified subset, e.g. rank < 25.
            sample.append({**question, "rank_in_type": rank})
    return sample


def build_benchmark_sample() -> list[dict]:
    """Read the raw queries, convert them, sample them, and save eval/questions_multihop.jsonl."""
    config = load_config()
    articles = load_multihop_articles(project_path(config["paths"]["multihop_corpus"]))
    url_to_doc_id = map_url_to_doc_id(articles)
    with open(project_path(config["paths"]["multihop_queries"]), encoding="utf-8") as queries_file:
        raw_queries = json.load(queries_file)
    questions = []
    for position, raw_query in enumerate(raw_queries):
        questions.append(convert_query(position, raw_query, url_to_doc_id))
    benchmark = config["benchmark"]
    sample = sample_per_type(questions, benchmark["queries_per_type"], benchmark["sample_seed"])
    write_jsonl(sample, project_path(config["paths"]["eval_dir"]) / "questions_multihop.jsonl")
    print(f"Saved {len(sample)} questions to eval/questions_multihop.jsonl")
    return sample


if __name__ == "__main__":
    build_benchmark_sample()
