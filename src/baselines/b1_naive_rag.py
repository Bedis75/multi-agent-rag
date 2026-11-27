"""B1: naive RAG, dense retrieval followed by one generation call."""

import time

from src.baselines.rag_answer import write_rag_answer
from src.record import build_record
from src.retrieval.retriever import retrieve_dense
from src.trace import make_step


def answer_b1(question: str, resources: dict, config: dict) -> dict:
    """Run B1 for one question: retrieve with embeddings only, then answer."""
    start = time.monotonic()
    passages = retrieve_dense(resources, question, config)
    retrieve_step = make_step(
        "retrieve_dense", {"query": question}, {"chunk_ids": [passage["chunk_id"] for passage in passages]}, time.monotonic() - start
    )
    parsed, raw_text, answer_step = write_rag_answer(question, passages, config)
    return build_record("b1", question, passages, parsed, raw_text, [retrieve_step, answer_step])
