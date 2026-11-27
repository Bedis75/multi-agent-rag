"""Build, save and search the lexical BM25 index over the chunks."""

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.retrieval.passage import make_passage


def tokenize(text: str) -> list[str]:
    """Lowercase a text and split it into word tokens."""
    return re.findall(r"\w+", text.lower())


def bm25_index_path(index_dir: Path, corpus_name: str) -> Path:
    """Return where the BM25 index of a corpus is saved."""
    return index_dir / f"bm25_{corpus_name}.pkl"


def build_bm25_index(chunks: list[dict], fingerprint: str) -> dict:
    """Build a BM25 index and keep the chunks in the same order as its rows."""
    tokenized_chunks = [tokenize(chunk["text"]) for chunk in chunks]
    return {
        "fingerprint": fingerprint,
        "bm25": BM25Okapi(tokenized_chunks),
        "chunks": chunks,
    }


def save_bm25_index(bm25_index: dict, index_path: Path) -> None:
    """Save the BM25 index to disk with pickle."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "wb") as index_file:
        pickle.dump(bm25_index, index_file)


def load_bm25_index(index_path: Path) -> dict:
    """Load a BM25 index that save_bm25_index wrote."""
    with open(index_path, "rb") as index_file:
        return pickle.load(index_file)


def bm25_index_is_current(index_path: Path, fingerprint: str) -> bool:
    """Tell whether the saved BM25 index was built from exactly these chunks."""
    if not index_path.exists():
        return False
    return load_bm25_index(index_path)["fingerprint"] == fingerprint


def search_bm25(bm25_index: dict, query: str, k: int) -> list[dict]:
    """Return the k chunks with the highest BM25 score, best first."""
    scores = bm25_index["bm25"].get_scores(tokenize(query))
    ranked_rows = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    hits = []
    for row in ranked_rows[:k]:
        chunk = bm25_index["chunks"][row]
        hits.append(make_passage(chunk["chunk_id"], chunk, chunk["text"], scores[row]))
    return hits
