"""Turn one raw corpus into cleaned articles and chunks saved in data/processed."""

from pathlib import Path

from src.config import project_path
from src.ingestion.chunk import chunk_documents
from src.ingestion.clean import clean_articles
from src.ingestion.load_bbc import load_bbc_articles
from src.ingestion.load_multihop import load_multihop_articles
from src.jsonl_files import read_jsonl, write_json, write_jsonl


def load_raw_articles(corpus_name: str, config: dict) -> list[dict]:
    """Call the loader that matches the corpus name."""
    if corpus_name == "multihop":
        return load_multihop_articles(project_path(config["paths"]["multihop_corpus"]))
    if corpus_name == "bbc":
        return load_bbc_articles(project_path(config["paths"]["bbc_dir"]))
    raise ValueError(f"Unknown corpus: {corpus_name}")


def processed_file(corpus_name: str, kind: str, config: dict) -> Path:
    """Return the path of a processed file, for example data/processed/bbc_chunks.jsonl."""
    extension = "json" if kind == "cleaning_report" else "jsonl"
    file_name = f"{corpus_name}_{kind}.{extension}"
    return project_path(config["paths"]["processed_dir"]) / file_name


def prepare_corpus(corpus_name: str, config: dict) -> list[dict]:
    """Load, clean and chunk one corpus, save every step, and return the chunks."""
    raw_articles = load_raw_articles(corpus_name, config)
    articles, report = clean_articles(raw_articles, config["cleaning"]["min_words"])
    write_json(report, processed_file(corpus_name, "cleaning_report", config))
    write_jsonl(articles, processed_file(corpus_name, "articles", config))
    chunks = chunk_documents(
        articles,
        config["chunking"]["chunk_size_words"],
        config["chunking"]["chunk_overlap_words"],
    )
    write_jsonl(chunks, processed_file(corpus_name, "chunks", config))
    return chunks


def load_chunks(corpus_name: str, config: dict) -> list[dict]:
    """Read the chunks of a corpus that prepare_corpus saved earlier."""
    return read_jsonl(processed_file(corpus_name, "chunks", config))
