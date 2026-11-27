"""Load the MultiHop-RAG news articles into our common article format."""

import json
from pathlib import Path


def make_multihop_doc_id(position: int) -> str:
    """Build the stable doc_id of an article from its position in corpus.json."""
    return f"mh-{position:03d}"


def load_multihop_articles(corpus_path: Path) -> list[dict]:
    """Read corpus.json and return one article dictionary per news article."""
    with open(corpus_path, encoding="utf-8") as corpus_file:
        raw_articles = json.load(corpus_file)
    articles = []
    for position, raw in enumerate(raw_articles):
        articles.append({
            "doc_id": make_multihop_doc_id(position),
            "title": raw["title"] or "",
            "source": raw["source"] or "",
            "date": raw["published_at"] or "",
            "category": raw["category"] or "",
            "url": raw["url"] or "",
            "text": raw["body"] or "",
        })
    return articles
