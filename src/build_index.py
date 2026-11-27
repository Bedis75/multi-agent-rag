"""Entry point: prepare both corpora and build their dense and BM25 indexes.

Run with: python -m src.build_index
"""

from sentence_transformers import SentenceTransformer

from src.config import load_config, project_path
from src.ingestion.prepare_corpus import prepare_corpus
from src.retrieval.bm25_index import (
    bm25_index_is_current,
    bm25_index_path,
    build_bm25_index,
    save_bm25_index,
)
from src.retrieval.dense_index import dense_index_is_current, open_chroma_client, write_dense_index
from src.retrieval.embedder import embed_texts, load_embedding_model
from src.retrieval.fingerprint import fingerprint_chunks


def build_dense_if_needed(corpus_name: str, chunks: list[dict], model: SentenceTransformer, config: dict) -> None:
    """Embed the chunks and write the Chroma collection, unless it is already up to date."""
    client = open_chroma_client(project_path(config["paths"]["index_dir"]))
    fingerprint = fingerprint_chunks(chunks, config["models"]["embedding_model"])
    if dense_index_is_current(client, corpus_name, fingerprint):
        print(f"[{corpus_name}] dense index already up to date, skipped")
        return
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(model, texts, config["models"]["embedding_batch_size"])
    write_dense_index(client, corpus_name, chunks, embeddings, fingerprint, config["index"]["chroma_add_batch_size"])
    print(f"[{corpus_name}] dense index built: {len(chunks)} chunks")


def build_bm25_if_needed(corpus_name: str, chunks: list[dict], config: dict) -> None:
    """Build and save the BM25 index, unless it is already up to date."""
    index_path = bm25_index_path(project_path(config["paths"]["index_dir"]), corpus_name)
    fingerprint = fingerprint_chunks(chunks)
    if bm25_index_is_current(index_path, fingerprint):
        print(f"[{corpus_name}] BM25 index already up to date, skipped")
        return
    save_bm25_index(build_bm25_index(chunks, fingerprint), index_path)
    print(f"[{corpus_name}] BM25 index built: {len(chunks)} chunks")


def build_all_indexes() -> None:
    """Prepare every corpus listed in config.yaml and build both of its indexes."""
    config = load_config()
    model = load_embedding_model(config["models"]["embedding_model"])
    for corpus_name in config["corpora"]:
        chunks = prepare_corpus(corpus_name, config)
        print(f"[{corpus_name}] {len(chunks)} chunks prepared")
        build_dense_if_needed(corpus_name, chunks, model, config)
        build_bm25_if_needed(corpus_name, chunks, config)


if __name__ == "__main__":
    build_all_indexes()
