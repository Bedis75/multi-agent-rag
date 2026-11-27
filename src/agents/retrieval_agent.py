"""Retrieval agent: one hybrid + rerank search per query (the same retriever as B2), merged without duplicates."""

import time

from src.agents.state import AgentState
from src.retrieval.retriever import retrieve_hybrid_reranked
from src.trace import make_step


def interleave_rankings(rankings: list[list[dict]]) -> list[dict]:
    """Take rank 1 of every list, then rank 2 of every list, and so on, skipping repeated chunks."""
    merged = []
    seen_chunk_ids = set()
    longest = max((len(ranking) for ranking in rankings), default=0)
    for rank in range(longest):
        for ranking in rankings:
            if rank < len(ranking) and ranking[rank]["chunk_id"] not in seen_chunk_ids:
                seen_chunk_ids.add(ranking[rank]["chunk_id"])
                merged.append(ranking[rank])
    return merged


def append_new_passages(existing: list[dict], new: list[dict]) -> list[dict]:
    """Keep the existing passages first and add the new ones that are not already there."""
    existing_ids = {passage["chunk_id"] for passage in existing}
    added = [passage for passage in new if passage["chunk_id"] not in existing_ids]
    return existing + added


def retrieve_for_queries(state: AgentState, resources: dict, settings: dict) -> dict:
    """Search every pending query and add the new passages after the ones already found."""
    start = time.monotonic()
    rankings = [retrieve_hybrid_reranked(resources, query, settings) for query in state["pending_queries"]]
    passages = append_new_passages(state["passages"], interleave_rankings(rankings))
    step_input = {"queries": state["pending_queries"]}
    step_output = {"chunk_ids": [passage["chunk_id"] for passage in passages]}
    step = make_step("retrieval_agent", step_input, step_output, time.monotonic() - start)
    return {
        "passages": passages,
        "retained_passages": passages,
        "pending_queries": [],
        "trace": state["trace"] + [step],
    }
