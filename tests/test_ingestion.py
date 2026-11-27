"""Tests for loading, cleaning and chunking."""

import pytest

from src.config import load_config, project_path
from src.ingestion.chunk import chunk_documents, split_into_windows
from src.ingestion.clean import clean_articles, clean_text
from src.ingestion.load_bbc import load_bbc_articles
from src.ingestion.load_multihop import load_multihop_articles


def make_article(doc_id: str, text: str) -> dict:
    """Build a minimal article for the tests."""
    return {"doc_id": doc_id, "title": "", "source": "", "date": "", "category": "", "url": "", "text": text}


def test_clean_text_collapses_whitespace_and_control_characters() -> None:
    assert clean_text("  hello\t\x00world \n\n again  ") == "hello world again"


def test_clean_articles_removes_empty_short_and_duplicates() -> None:
    long_text = "word " * 60
    articles = [
        make_article("a", long_text),
        make_article("b", "   "),
        make_article("c", "too short"),
        make_article("d", long_text.upper()),
        make_article("e", long_text + "extra"),
    ]
    kept, report = clean_articles(articles, min_words=50)
    assert [article["doc_id"] for article in kept] == ["a", "e"]
    assert report["removed_doc_ids"] == {"empty": ["b"], "too_short": ["c"], "duplicate": ["d"]}
    assert report["raw_articles"] == 5 and report["kept_articles"] == 2


def test_split_into_windows_overlaps_and_covers_the_text() -> None:
    words = [f"w{index}" for index in range(25)]
    windows = split_into_windows(" ".join(words), chunk_size=10, chunk_overlap=3)
    assert windows[0].split() == words[0:10]
    assert windows[1].split()[:3] == words[7:10]
    assert windows[-1].split()[-1] == "w24"


def test_split_into_windows_short_text_gives_one_chunk() -> None:
    assert split_into_windows("one two three", chunk_size=10, chunk_overlap=3) == ["one two three"]


def test_split_into_windows_rejects_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        split_into_windows("a b c", chunk_size=5, chunk_overlap=5)


def test_chunk_documents_keeps_doc_id_position_and_metadata() -> None:
    article = make_article("doc-1", " ".join(["x"] * 25))
    article["category"] = "sport"
    chunks = chunk_documents([article], chunk_size=10, chunk_overlap=2)
    assert [chunk["chunk_id"] for chunk in chunks] == ["doc-1#0", "doc-1#1", "doc-1#2"]
    assert all(chunk["doc_id"] == "doc-1" and chunk["category"] == "sport" for chunk in chunks)


@pytest.mark.skipif(not project_path("data/raw/multihop/corpus.json").exists(), reason="raw data missing")
def test_load_multihop_articles_gives_unique_doc_ids() -> None:
    articles = load_multihop_articles(project_path(load_config()["paths"]["multihop_corpus"]))
    assert len(articles) == 609
    assert len({article["doc_id"] for article in articles}) == 609


@pytest.mark.skipif(not project_path("data/raw/bbc").exists(), reason="raw data missing")
def test_load_bbc_articles_gives_unique_doc_ids() -> None:
    articles = load_bbc_articles(project_path(load_config()["paths"]["bbc_dir"]))
    assert len(articles) == 2225
    assert len({article["doc_id"] for article in articles}) == 2225
