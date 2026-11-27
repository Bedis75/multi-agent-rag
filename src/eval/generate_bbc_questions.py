"""Generate 40 candidate BBC News questions into eval/questions_bbc_draft.jsonl, for human review.

Run with: python -m src.eval.generate_bbc_questions
"""

import random

from src.config import load_config, project_path
from src.json_reply import parse_json_reply
from src.jsonl_files import read_jsonl, write_jsonl
from src.llm_client import call_claude
from src.retrieval.dense_index import search_dense
from src.retrieval.embedder import embed_query
from src.retrieval.retriever import load_retrieval_resources

SINGLE_DOCUMENT_PROMPT = """You write test questions for a search assistant over BBC News articles.
Read the article and write one factual question that this article answers on its own.
The question must name the people, teams or companies involved so it makes sense without the article.
The answer must be short (a name, number, date or a few words) and stated explicitly in the article.
Reply with JSON only: {"question": "...", "answer": "...", "supporting_quote": "..."}"""

MULTI_DOCUMENT_PROMPT = """You write test questions for a search assistant over BBC News articles.
Read the two articles and write one question whose answer needs facts from BOTH articles
(for example a comparison, or a link between two events). Name the people, teams or companies involved.
The answer must be short and follow from facts stated explicitly in the articles.
Reply with JSON only: {"question": "...", "answer": "...", "supporting_quote_1": "...", "supporting_quote_2": "..."}"""

UNANSWERABLE_PROMPT = """You write test questions for a search assistant over BBC News articles.
Read the article and write one realistic question on the same topic that this article does NOT answer:
ask for a specific fact (a figure, a date, a name) that is not stated anywhere in it.
Reply with JSON only: {"question": "...", "why_unanswerable": "..."}"""


def ask_for_question(prompt: str, articles: list[dict], config: dict) -> dict | None:
    """Show Claude one or two articles and return the question it writes."""
    article_blocks = [f"Article [{article['doc_id']}]:\n{article['text']}" for article in articles]
    user_message = "\n\n".join(article_blocks)
    reply = call_claude(prompt, user_message, config["llm"]["effort"]["question_generator"], config)
    return parse_json_reply(reply["text"])


def find_related_article(article: dict, resources: dict, articles_by_id: dict) -> dict | None:
    """Return the most similar other article of the same category, found by dense search."""
    query_vector = embed_query(resources["embedding_model"], article["text"])
    for hit in search_dense(resources["collection"], query_vector, k=20):
        candidate = articles_by_id[hit["doc_id"]]
        if candidate["doc_id"] != article["doc_id"] and candidate["category"] == article["category"]:
            return candidate
    return None


def make_draft(number: int, question_type: str, generated: dict, evidence: list[str]) -> dict:
    """Build one draft question record, marked as not yet reviewed."""
    return {
        "question_id": f"bbcq-{number:03d}",
        "question": generated["question"],
        "answer": generated.get("answer", "Insufficient information"),
        "question_type": question_type,
        "evidence_doc_ids": evidence,
        "generator_notes": {key: value for key, value in generated.items() if key not in ("question", "answer")},
        "review_status": "draft",
    }


def plan_question_types(counts: dict) -> list[str]:
    """List the question type of each draft, in order: single, then multi, then unanswerable."""
    return (
        ["single_document"] * counts["single_document"]
        + ["multi_document"] * counts["multi_document"]
        + ["null"] * counts["unanswerable"]
    )


def generate_one(question_type: str, article: dict, resources: dict, articles_by_id: dict, config: dict) -> tuple[dict | None, list[str]]:
    """Generate one question of the given type from an article; return it and its evidence doc_ids."""
    if question_type == "single_document":
        return ask_for_question(SINGLE_DOCUMENT_PROMPT, [article], config), [article["doc_id"]]
    if question_type == "multi_document":
        partner = find_related_article(article, resources, articles_by_id)
        if partner is None:
            return None, []
        generated = ask_for_question(MULTI_DOCUMENT_PROMPT, [article, partner], config)
        return generated, [article["doc_id"], partner["doc_id"]]
    # An unanswerable question has no evidence; the article it was written from is kept in the notes.
    generated = ask_for_question(UNANSWERABLE_PROMPT, [article], config)
    if generated is not None:
        generated["written_from_doc_id"] = article["doc_id"]
    return generated, []


def generate_drafts(articles: list[dict], resources: dict, config: dict) -> list[dict]:
    """Pick articles with a fixed seed and generate one question from each."""
    counts = config["bbc_questions"]
    question_types = plan_question_types(counts)
    with_category = [article for article in articles if article["category"]]
    picked = random.Random(counts["sample_seed"]).sample(with_category, len(question_types))
    articles_by_id = {article["doc_id"]: article for article in articles}
    drafts = []
    for question_type, article in zip(question_types, picked):
        generated, evidence = generate_one(question_type, article, resources, articles_by_id, config)
        if generated is None:
            print(f"  skipped {article['doc_id']} ({question_type}): no usable reply")
            continue
        drafts.append(make_draft(len(drafts) + 1, question_type, generated, evidence))
    return drafts


def build_bbc_draft() -> None:
    """Generate the draft BBC question set and save it for human review."""
    config = load_config()
    articles = read_jsonl(project_path(config["paths"]["processed_dir"]) / "bbc_articles.jsonl")
    resources = load_retrieval_resources("bbc", config)
    drafts = generate_drafts(articles, resources, config)
    write_jsonl(drafts, project_path(config["paths"]["eval_dir"]) / "questions_bbc_draft.jsonl")
    print(f"Saved {len(drafts)} draft questions to eval/questions_bbc_draft.jsonl (review before use)")


if __name__ == "__main__":
    build_bbc_draft()
