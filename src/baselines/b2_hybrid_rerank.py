"""B2: the strong baseline, hybrid retrieval (BM25 + dense, RRF) + reranking + one generation call."""

import time

from src.baselines.rag_answer import write_rag_answer
from src.record import build_record
from src.retrieval.retriever import retrieve_hybrid_reranked
from src.trace import make_step


def answer_b2(question: str, resources: dict, config: dict) -> dict:
    """Run B2 for one question: hybrid search, rerank, then answer."""
    start = time.monotonic()
    passages = retrieve_hybrid_reranked(resources, question, config)
    retrieve_step = make_step(
        "retrieve_hybrid_reranked", {"query": question}, {"chunk_ids": [passage["chunk_id"] for passage in passages]}, time.monotonic() - start
    )
    parsed, raw_text, answer_step = write_rag_answer(question, passages, config)
    return build_record("b2", question, passages, parsed, raw_text, [retrieve_step, answer_step])
