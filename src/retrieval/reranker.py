"""Rerank candidate passages with a cross-encoder that reads the question and passage together."""

from sentence_transformers import CrossEncoder


def load_reranker(model_name: str) -> CrossEncoder:
    """Load the cross-encoder on the CPU."""
    return CrossEncoder(model_name, device="cpu")


def rerank_passages(reranker: CrossEncoder, query: str, passages: list[dict], top_n: int) -> list[dict]:
    """Score every (query, passage) pair and keep the top_n passages, best first."""
    if not passages:
        return []
    pairs = [(query, passage["text"]) for passage in passages]
    scores = reranker.predict(pairs, show_progress_bar=False)
    scored = []
    for passage, score in zip(passages, scores):
        scored.append({**passage, "score": float(score)})
    scored.sort(key=get_score, reverse=True)
    return scored[:top_n]


def get_score(passage: dict) -> float:
    """Return a passage's score (used as the sort key)."""
    return passage["score"]
