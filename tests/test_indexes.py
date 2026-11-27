"""Tests for the BM25 and ChromaDB indexes, using tiny fake chunks and vectors."""

from pathlib import Path

from src.retrieval.bm25_index import (
    bm25_index_is_current,
    build_bm25_index,
    load_bm25_index,
    save_bm25_index,
    search_bm25,
    tokenize,
)
from src.retrieval.dense_index import (
    dense_index_is_current,
    open_chroma_client,
    open_dense_collection,
    search_dense,
    write_dense_index,
)
from src.retrieval.fingerprint import fingerprint_chunks


def make_chunk(chunk_id: str, text: str) -> dict:
    """Build a minimal chunk for the tests."""
    doc_id = chunk_id.split("#")[0]
    return {
        "chunk_id": chunk_id, "doc_id": doc_id, "position": 0, "text": text,
        "title": "", "source": "", "date": "", "category": "", "url": "",
    }


CHUNKS = [
    make_chunk("a#0", "the striker scored twice in the cup final"),
    make_chunk("b#0", "the central bank raised interest rates again"),
    make_chunk("c#0", "a new phone with a faster chip was released"),
]
FAKE_VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Hello, World! It's 2024.") == ["hello", "world", "it", "s", "2024"]


def test_bm25_search_finds_the_matching_chunk(tmp_path: Path) -> None:
    fingerprint = fingerprint_chunks(CHUNKS)
    index_path = tmp_path / "bm25_test.pkl"
    save_bm25_index(build_bm25_index(CHUNKS, fingerprint), index_path)
    hits = search_bm25(load_bm25_index(index_path), "interest rates", k=2)
    assert hits[0]["chunk_id"] == "b#0"
    assert bm25_index_is_current(index_path, fingerprint)
    assert not bm25_index_is_current(index_path, "another fingerprint")


def test_fingerprint_changes_when_text_or_setting_changes() -> None:
    changed = [make_chunk("a#0", "different text")] + CHUNKS[1:]
    assert fingerprint_chunks(CHUNKS) != fingerprint_chunks(changed)
    assert fingerprint_chunks(CHUNKS, "model-a") != fingerprint_chunks(CHUNKS, "model-b")


def test_dense_index_is_idempotent_and_searchable(tmp_path: Path) -> None:
    client = open_chroma_client(tmp_path / "chroma")
    fingerprint = fingerprint_chunks(CHUNKS, "fake-model")
    assert not dense_index_is_current(client, "test", fingerprint)
    write_dense_index(client, "test", CHUNKS, FAKE_VECTORS, fingerprint, batch_size=2)
    assert dense_index_is_current(client, "test", fingerprint)
    write_dense_index(client, "test", CHUNKS, FAKE_VECTORS, fingerprint, batch_size=2)
    collection = open_dense_collection(client, "test")
    assert collection.count() == 3
    hits = search_dense(collection, [0.1, 0.9, 0.0], k=1)
    assert hits[0]["chunk_id"] == "b#0" and hits[0]["doc_id"] == "b"
