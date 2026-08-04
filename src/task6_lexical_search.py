"""Task 6 - Vietnamese-friendly BM25 lexical search over the same chunks."""
from __future__ import annotations

import re
from rank_bm25 import BM25Okapi

from .query_processing import expand_query
from .task4_chunking_indexing import chunk_documents, load_documents

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
CORPUS: list[dict] = []
_BM25: BM25Okapi | None = None


def tokenize(text: str) -> list[str]:
    """Lower-case Unicode tokenization suitable for Vietnamese and English text."""
    return TOKEN_RE.findall((text or "").lower())


def build_bm25_index(corpus: list[dict]):
    """Build a BM25Okapi index for a chunk corpus."""
    if not corpus:
        return None
    return BM25Okapi([tokenize(doc.get("content", "")) for doc in corpus])


def _ensure_index() -> tuple[list[dict], BM25Okapi | None]:
    global CORPUS, _BM25
    if _BM25 is None:
        CORPUS = chunk_documents(load_documents())
        _BM25 = build_bm25_index(CORPUS)
    return CORPUS, _BM25


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """Return positive-scoring BM25 chunks sorted by descending score."""
    query = (query or "").strip()
    if not query or top_k <= 0:
        return []
    corpus, bm25 = _ensure_index()
    if not corpus or bm25 is None:
        return []
    scores = bm25.get_scores(tokenize(expand_query(query)))
    ranked = sorted(range(len(scores)), key=lambda idx: float(scores[idx]), reverse=True)
    results: list[dict] = []
    for idx in ranked:
        score = float(scores[idx])
        if score <= 0:
            continue
        results.append({
            "content": corpus[idx]["content"],
            "score": score,
            "metadata": dict(corpus[idx].get("metadata", {})),
            "source": "lexical",
        })
        if len(results) >= top_k:
            break
    return results


if __name__ == "__main__":
    for result in lexical_search("học phí hạn nộp", top_k=5):
        print(f"[{result['score']:.4f}] {result['content'][:100]}")
