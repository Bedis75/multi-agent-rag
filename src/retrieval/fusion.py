"""Reciprocal Rank Fusion (RRF) of several rankings of passages."""


def fuse_rankings(rankings: list[list[dict]], rrf_k: int) -> list[dict]:
    """Merge rankings: each passage scores the sum of 1 / (rrf_k + rank) over the rankings."""
    fused_scores = {}
    passages_by_id = {}
    for ranking in rankings:
        for rank, passage in enumerate(ranking, start=1):
            chunk_id = passage["chunk_id"]
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            passages_by_id[chunk_id] = passage
    ordered_ids = sorted(fused_scores, key=fused_scores.__getitem__, reverse=True)
    fused = []
    for chunk_id in ordered_ids:
        fused.append({**passages_by_id[chunk_id], "score": fused_scores[chunk_id]})
    return fused
