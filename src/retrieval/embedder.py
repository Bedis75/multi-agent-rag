"""Load the Sentence Transformers model and turn texts into embeddings on CPU."""

from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name: str) -> SentenceTransformer:
    """Load the embedding model on the CPU."""
    return SentenceTransformer(model_name, device="cpu")


def embed_texts(model: SentenceTransformer, texts: list[str], batch_size: int) -> list[list[float]]:
    """Embed texts as unit-length vectors so cosine similarity is a dot product."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > batch_size,
    )
    return vectors.tolist()


def embed_query(model: SentenceTransformer, query: str) -> list[float]:
    """Embed a single question with the same settings as the chunks."""
    vector = model.encode(query, normalize_embeddings=True)
    return vector.tolist()
