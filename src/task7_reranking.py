"""
Task 7 — Reranking Module Wrapper.

Directs reranking calls to src/reranker.py.
"""

from typing import Any, Dict, List
from src.reranker import rerank, load_reranker


def rerank_cross_encoder(
    query: str, candidates: List[Dict[str, Any]], top_k: int = 5
) -> List[Dict[str, Any]]:
    """Rerank candidates using cross-encoder reranker from src/reranker.py."""
    return rerank(query, candidates, top_k=top_k)


def rerank_rrf(
    ranked_lists: List[List[Dict[str, Any]]], top_k: int = 5, k: int = 60
) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion — gộp kết quả từ nhiều rankers.

    RRF(d) = Σ 1 / (k + rank_r(d))
    """
    rrf_scores: Dict[str, float] = {}
    content_map: Dict[str, Dict[str, Any]] = {}

    for ranked_list in ranked_lists:
        for rank_idx, item in enumerate(ranked_list, 1):
            key = item.get("content", "")
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank_idx)
            content_map[key] = item

    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    results: List[Dict[str, Any]] = []
    for content_key, score in sorted_items[:top_k]:
        item = content_map[content_key].copy()
        item["score"] = round(float(score), 4)
        item["rrf_score"] = round(float(score), 4)
        results.append(item)

    return results


def main() -> None:
    """Hàm chạy thử nghiệm Task 7."""
    dummy_candidates = [
        {"content": "Tuition fee payment schedule", "score": 0.8, "metadata": {}},
        {"content": "Scholarship eligibility requirements", "score": 0.6, "metadata": {}},
        {"content": "Library study room booking guide", "score": 0.5, "metadata": {}},
    ]
    results = rerank("tuition fee payment", dummy_candidates, top_k=2)
    for r in results:
        print(f"[{r.get('rerank_score', r.get('score')):.3f}] {r['content']}")


if __name__ == "__main__":
    main()
