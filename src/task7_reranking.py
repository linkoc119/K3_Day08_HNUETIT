"""Task 7 - RRF fusion and local Vietnamese cross-encoder reranking."""
from __future__ import annotations

from functools import lru_cache
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RERANKER_MODEL = "AITeamVN/Vietnamese_Reranker"
MAX_LENGTH = 2304
RRF_K = 60


@lru_cache(maxsize=1)
def _load_reranker():
    tokenizer = AutoTokenizer.from_pretrained(RERANKER_MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        RERANKER_MODEL, local_files_only=True
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device


def rerank_cross_encoder(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Score query/passage pairs with AITeamVN/Vietnamese_Reranker."""
    if not candidates or top_k <= 0:
        return []
    tokenizer, model, device = _load_reranker()
    scored: list[tuple[int, float]] = []
    batch_size = 4 if device.type == "cpu" else 16
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        pairs = [[query, item.get("content", "")] for item in batch]
        inputs = tokenizer(
            pairs, padding=True, truncation=True, max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs, return_dict=True).logits.view(-1).float().cpu().tolist()
        scored.extend((start + offset, float(score)) for offset, score in enumerate(logits))

    output: list[dict] = []
    for idx, rerank_score in sorted(scored, key=lambda pair: pair[1], reverse=True)[:top_k]:
        item = dict(candidates[idx])
        item["retrieval_score"] = float(item.get("score", 0.0))
        item["rerank_score"] = rerank_score
        item["score"] = rerank_score
        output.append(item)
    return output


def _cosine(left: list[float], right: list[float]) -> float:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def rerank_mmr(query_embedding: list[float], candidates: list[dict], top_k: int = 5,
               lambda_param: float = 0.7) -> list[dict]:
    """Select relevant but non-redundant candidates with MMR."""
    if not candidates or top_k <= 0:
        return []
    if not 0 <= lambda_param <= 1:
        raise ValueError("lambda_param must be in [0, 1]")
    if any("embedding" not in item for item in candidates):
        raise ValueError("MMR candidates must contain an embedding")

    selected: list[int] = []
    remaining = list(range(len(candidates)))
    output: list[dict] = []
    while remaining and len(selected) < top_k:
        best_idx, best_score = remaining[0], float("-inf")
        for idx in remaining:
            relevance = _cosine(query_embedding, candidates[idx]["embedding"])
            redundancy = max(
                (_cosine(candidates[idx]["embedding"], candidates[j]["embedding"])
                 for j in selected), default=0.0,
            )
            score = lambda_param * relevance - (1 - lambda_param) * redundancy
            if score > best_score:
                best_idx, best_score = idx, score
        item = dict(candidates[best_idx])
        item["score"] = float(best_score)
        output.append(item)
        selected.append(best_idx)
        remaining.remove(best_idx)
    return output


def _identity(item: dict) -> str:
    metadata = item.get("metadata") or {}
    doc_id = metadata.get("doc_id")
    chunk_index = metadata.get("chunk_index")
    return f"{doc_id}::{chunk_index}" if doc_id is not None else item.get("content", "")


def rerank_rrf(ranked_lists: list[list[dict]], top_k: int = 5, k: int = RRF_K) -> list[dict]:
    """Fuse ranked lists using Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    if top_k <= 0 or k < 0:
        return []
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for ranked in ranked_lists:
        seen: set[str] = set()
        for rank, item in enumerate(ranked, 1):
            key = _identity(item)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            items.setdefault(key, item)
    output = []
    for key in sorted(scores, key=scores.get, reverse=True)[:top_k]:
        item = dict(items[key])
        item["score"] = float(scores[key])
        item["rrf_score"] = float(scores[key])
        output.append(item)
    return output


def rerank(query: str, candidates: list[dict], top_k: int = 5,
           method: str = "cross_encoder") -> list[dict]:
    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    if method == "rrf":
        return rerank_rrf([candidates], top_k)
    if method == "mmr":
        raise ValueError("Use rerank_mmr with a query embedding")
    raise ValueError(f"Unknown rerank method: {method}")
