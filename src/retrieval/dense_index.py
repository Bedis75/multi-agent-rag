"""Store chunk embeddings in ChromaDB and search them by cosine similarity."""

from pathlib import Path

from src.retrieval.passage import make_passage
from src.retrieval.sqlite_check import require_sqlite_version

# ChromaDB fails at import time on an old sqlite, so we check first with a clearer message.
require_sqlite_version()

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402

CHUNK_METADATA_FIELDS = ["doc_id", "position", "title", "source", "date", "category", "url"]


def open_chroma_client(index_dir: Path) -> chromadb.ClientAPI:
    """Open (or create) the ChromaDB database stored in the index folder."""
    index_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(index_dir), settings=Settings(anonymized_telemetry=False))


def dense_index_is_current(client: chromadb.ClientAPI, collection_name: str, fingerprint: str) -> bool:
    """Tell whether the collection exists and was built from exactly these chunks."""
    existing_names = [collection.name for collection in client.list_collections()]
    if collection_name not in existing_names:
        return False
    collection = client.get_collection(collection_name, embedding_function=None)
    return collection.metadata.get("fingerprint") == fingerprint


def chunk_metadata(chunk: dict) -> dict:
    """Keep only the chunk fields that ChromaDB stores as metadata."""
    metadata = {}
    for field in CHUNK_METADATA_FIELDS:
        metadata[field] = chunk[field]
    return metadata


def write_dense_index(
    client: chromadb.ClientAPI,
    collection_name: str,
    chunks: list[dict],
    embeddings: list[list[float]],
    fingerprint: str,
    batch_size: int,
) -> None:
    """Replace the collection with the given chunks and their precomputed embeddings."""
    existing_names = [collection.name for collection in client.list_collections()]
    if collection_name in existing_names:
        client.delete_collection(collection_name)
    # embedding_function=None: we always pass our own vectors, so Chroma never downloads a model.
    collection = client.create_collection(
        collection_name,
        metadata={"fingerprint": fingerprint, "hnsw:space": "cosine"},
        embedding_function=None,
    )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        collection.add(
            ids=[chunk["chunk_id"] for chunk in batch],
            embeddings=embeddings[start:start + batch_size],
            documents=[chunk["text"] for chunk in batch],
            metadatas=[chunk_metadata(chunk) for chunk in batch],
        )


def open_dense_collection(client: chromadb.ClientAPI, collection_name: str) -> chromadb.Collection:
    """Open an existing collection without attaching any embedding function."""
    return client.get_collection(collection_name, embedding_function=None)


def search_dense(collection: chromadb.Collection, query_embedding: list[float], k: int) -> list[dict]:
    """Return the k chunks closest to the query vector, best first."""
    result = collection.query(query_embeddings=[query_embedding], n_results=k)
    hits = []
    for index, chunk_id in enumerate(result["ids"][0]):
        # Chroma returns a cosine distance; 1 - distance is the cosine similarity.
        similarity = 1.0 - result["distances"][0][index]
        hits.append(make_passage(chunk_id, result["metadatas"][0][index], result["documents"][0][index], similarity))
    return hits
