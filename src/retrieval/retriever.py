"""The two retrievers used by the systems: dense only (B1) and hybrid + rerank (B2 and agents)."""

from src.config import project_path
from src.retrieval.bm25_index import bm25_index_path, load_bm25_index, search_bm25
from src.retrieval.dense_index import open_chroma_client, open_dense_collection, search_dense
from src.retrieval.embedder import embed_query, load_embedding_model
from src.retrieval.fusion import fuse_rankings
from src.retrieval.reranker import load_reranker, rerank_passages


def load_retrieval_resources(corpus_name: str, config: dict) -> dict:
    """Load the models and both indexes of one corpus (slow: do it once)."""
    index_dir = project_path(config["paths"]["index_dir"])
    return {
        "corpus_name": corpus_name,
        "embedding_model": load_embedding_model(config["models"]["embedding_model"]),
        "reranker": load_reranker(config["models"]["reranker_model"]),
        "collection": open_dense_collection(open_chroma_client(index_dir), corpus_name),
        "bm25_index": load_bm25_index(bm25_index_path(index_dir, corpus_name)),
    }


def retrieve_dense(resources: dict, query: str, config: dict) -> list[dict]:
    """B1 retriever: the top passages by embedding similarity only."""
    query_vector = embed_query(resources["embedding_model"], query)
    return search_dense(resources["collection"], query_vector, config["retrieval"]["final_passages"])


def retrieve_hybrid_reranked(resources: dict, query: str, config: dict) -> list[dict]:
    """B2 retriever: BM25 and dense candidates, fused with RRF, then reranked by the cross-encoder."""
    settings = config["retrieval"]
    query_vector = embed_query(resources["embedding_model"], query)
    dense_hits = search_dense(resources["collection"], query_vector, settings["candidates_per_retriever"])
    bm25_hits = search_bm25(resources["bm25_index"], query, settings["candidates_per_retriever"])
    candidates = fuse_rankings([dense_hits, bm25_hits], settings["rrf_k"])
    return rerank_passages(resources["reranker"], query, candidates, settings["final_passages"])
