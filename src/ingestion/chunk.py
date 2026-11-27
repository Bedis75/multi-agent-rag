"""Split articles into overlapping word windows (chunks)."""

METADATA_FIELDS = ["title", "source", "date", "category", "url"]


def split_into_windows(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Cut a text into windows of chunk_size words that share chunk_overlap words."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    words = text.split()
    step = chunk_size - chunk_overlap
    windows = []
    start = 0
    while True:
        windows.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
        start += step
    return windows


def make_chunk_id(doc_id: str, position: int) -> str:
    """Build the chunk identifier from its article and its position in the article."""
    return f"{doc_id}#{position}"


def chunk_documents(articles: list[dict], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Chunk every article and keep its doc_id, chunk position and metadata."""
    chunks = []
    for article in articles:
        windows = split_into_windows(article["text"], chunk_size, chunk_overlap)
        for position, window in enumerate(windows):
            chunk = {
                "chunk_id": make_chunk_id(article["doc_id"], position),
                "doc_id": article["doc_id"],
                "position": position,
                "text": window,
            }
            for field in METADATA_FIELDS:
                chunk[field] = article[field]
            chunks.append(chunk)
    return chunks
