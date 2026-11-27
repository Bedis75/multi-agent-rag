"""The common shape of a retrieved passage, used by every search function."""

PASSAGE_FIELDS = ["doc_id", "title", "source", "date"]


def make_passage(chunk_id: str, metadata: dict, text: str, score: float) -> dict:
    """Build a passage dictionary from a chunk's id, metadata, text and search score."""
    passage = {"chunk_id": chunk_id, "text": text, "score": float(score)}
    for field in PASSAGE_FIELDS:
        passage[field] = metadata[field]
    return passage
