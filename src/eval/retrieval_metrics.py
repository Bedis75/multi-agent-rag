"""Retrieval and citation metrics, computed at the level of documents (doc_id)."""


def hit_at_k(ranked_doc_ids: list[str], evidence_doc_ids: list[str], k: int) -> float:
    """1.0 if at least one evidence document is among the first k documents, else 0.0."""
    return 1.0 if set(ranked_doc_ids[:k]) & set(evidence_doc_ids) else 0.0


def recall_at_k(ranked_doc_ids: list[str], evidence_doc_ids: list[str], k: int) -> float:
    """Share of the evidence documents found among the first k documents."""
    found = set(ranked_doc_ids[:k]) & set(evidence_doc_ids)
    return len(found) / len(set(evidence_doc_ids))


def reciprocal_rank(ranked_doc_ids: list[str], evidence_doc_ids: list[str]) -> float:
    """1 / rank of the first evidence document in the ranking, or 0.0 if none is found (its mean is the MRR)."""
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in evidence_doc_ids:
            return 1.0 / rank
    return 0.0


def citation_accuracy(cited_doc_ids: list[str], evidence_doc_ids: list[str]) -> float | None:
    """Share of the cited documents that are in the evidence list (None if nothing is cited)."""
    if not cited_doc_ids:
        return None
    correct = [doc_id for doc_id in cited_doc_ids if doc_id in evidence_doc_ids]
    return len(correct) / len(cited_doc_ids)
