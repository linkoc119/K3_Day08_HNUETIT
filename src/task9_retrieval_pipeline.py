"""Task 9 - Hybrid retrieval: dense + BM25 -> RRF -> Vietnamese reranker."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from .task5_semantic_search import semantic_search
from .task6_lexical_search import lexical_search
from .task7_reranking import rerank_cross_encoder, rerank_rrf
from .task8_pageindex_vectorless import pageindex_search

SCORE_THRESHOLD = float(os.getenv("RAG_SCORE_THRESHOLD", "0.48"))
DEFAULT_TOP_K = 5
CANDIDATE_K = 10


def retrieve(query: str, top_k: int = DEFAULT_TOP_K,
             score_threshold: float = SCORE_THRESHOLD,
             use_reranking: bool = True) -> list[dict]:
    """Run hybrid retrieval and use PageIndex only when raw dense confidence is weak."""
    query = (query or "").strip()
    if not query or top_k <= 0:
        return []
    pool_k = max(CANDIDATE_K, top_k * 2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        dense_future = executor.submit(semantic_search, query, pool_k)
        sparse_future = executor.submit(lexical_search, query, pool_k)
        dense_results = dense_future.result()
        sparse_results = sparse_future.result()

    fused = rerank_rrf([dense_results, sparse_results], top_k=pool_k, k=60)
    for item in fused:
        item["source"] = "hybrid"

    if use_reranking and fused:
        try:
            final_results = rerank_cross_encoder(query, fused, top_k=top_k)
        except Exception:
            final_results = fused[:top_k]
    else:
        final_results = fused[:top_k]
    for item in final_results:
        item["source"] = "hybrid"

    best_dense_score = dense_results[0]["score"] if dense_results else float("-inf")
    if best_dense_score < score_threshold:
        fallback = pageindex_search(query, top_k=top_k)
        if fallback:
            return fallback
    return final_results[:top_k]


if __name__ == "__main__":
    for result in retrieve("Điều kiện xét học bổng là gì?", top_k=3):
        print(f"[{result['source']}] [{result['score']:.4f}] {result['content'][:100]}")
