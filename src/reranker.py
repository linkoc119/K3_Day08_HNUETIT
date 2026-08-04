"""
Task 7 — Reranking Module.

Module re-scores retrieved context candidates (from Vector Search, BM25, or Hybrid Search)
using a lightweight cross-encoder model (cross-encoder/ms-marco-MiniLM-L-6-v2) before passing
context to the LLM.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Configuration Constants
MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K_DEFAULT: int = 5

# Global lazy-loading singletons
_model: Any = None
_tokenizer: Any = None

# Paths
BASE_DIR = Path(__file__).parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

# Configure logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("reranker")
logger.setLevel(logging.INFO)

if not logger.handlers:
    # Console handler
    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setLevel(logging.INFO)
    c_format = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    c_handler.setFormatter(c_format)
    logger.addHandler(c_handler)

    # File handler
    f_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    f_handler.setLevel(logging.INFO)
    f_format = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    f_handler.setFormatter(f_format)
    logger.addHandler(f_handler)


def load_reranker() -> Tuple[Any, Any]:
    """Khởi tạo và nạp mô hình tokenizer và model cross-encoder (lazy loading).

    Chỉ nạp mô hình một lần duy nhất trên lần gọi đầu tiên.

    Returns:
        Tuple[Any, Any]: (tokenizer, model) đã sẵn sàng suy luận.
    """
    global _model, _tokenizer
    if _model is None or _tokenizer is None:
        logger.info(f"Loaded reranker model: {MODEL_NAME} on device: {DEVICE}")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE)
        _model.eval()
    return _tokenizer, _model


def _compute_rerank_scores(query: str, contents: List[str]) -> List[float]:
    """Tính toán rerank score cho danh sách chuỗi văn bản sử dụng batch inference.

    Args:
        query: Câu truy vấn của người dùng.
        contents: Danh sách nội dung cần chấm điểm.

    Returns:
        List[float]: Danh sách điểm số tương ứng.
    """
    tokenizer, model = load_reranker()
    pairs = [[query, content] for content in contents]

    inputs = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

        if logits.shape[-1] == 1:
            raw_scores = logits.squeeze(-1).tolist()
        else:
            raw_scores = logits[:, -1].tolist()

        if isinstance(raw_scores, float):
            raw_scores = [raw_scores]

    return [round(float(s), 4) for s in raw_scores]


def rerank(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = TOP_K_DEFAULT,
) -> List[Dict[str, Any]]:
    """Re-score retrieved candidates and return the most relevant top_k results.

    Parameters
    ----------
    query:
        User query string.
    candidates:
        List of retrieved chunks. Each chunk contains at least
        {'id': str, 'content': str, 'metadata': dict, 'score': float}.
    top_k:
        Number of top candidates to return.

    Returns
    -------
    List[Dict[str, Any]]
        List of reranked candidates ordered by descending rerank_score.
    """
    if not candidates:
        logger.info("Candidates list is empty. Returning empty list.")
        return []

    logger.info(f"Reranking {len(candidates)} candidates")

    try:
        contents = [c.get("content", "") for c in candidates]
        rerank_scores = _compute_rerank_scores(query, contents)

        reranked_candidates: List[Dict[str, Any]] = []

        for idx, candidate in enumerate(candidates):
            # Shallow copy to preserve original dict without mutating input reference
            item = candidate.copy()

            # Ensure id exists
            if "id" not in item:
                item["id"] = candidate.get("chunk_id", str(idx + 1))

            # Store rerank_score
            item["rerank_score"] = rerank_scores[idx]
            
            # Ensure score attribute exists for downstream retrieval pipeline compatibility
            if "score" not in item:
                item["score"] = item["rerank_score"]

            reranked_candidates.append(item)

        # Sort by rerank_score descending
        reranked_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        top_results = reranked_candidates[:top_k]

        logger.info(f"Returning top {len(top_results)}")
        return top_results

    except Exception as e:
        logger.error(f"Error during reranking model inference: {e}. Fallback to original candidates.")
        return candidates[:top_k]


def main() -> None:
    """Hàm chạy thử nghiệm mẫu cho reranker."""
    sample_query = "How can I apply for a scholarship?"
    sample_candidates = [
        {
            "id": "1",
            "content": "Scholarship applications are open for future undergraduate students.",
            "score": 0.74,
            "metadata": {"category": "scholarship"},
        },
        {
            "id": "2",
            "content": "Library opening hours are 8:00 AM to 9:00 PM on weekdays.",
            "score": 0.65,
            "metadata": {"category": "library"},
        },
        {
            "id": "3",
            "content": "RMIT offers full-tuition Vice-Chancellor's Scholars awards to outstanding applicants.",
            "score": 0.81,
            "metadata": {"category": "scholarship"},
        },
    ]

    results = rerank(sample_query, sample_candidates, top_k=2)
    print("\n=== RERANK TEST RESULTS ===")
    for r in results:
        print(f"ID: {r['id']} | Rerank Score: {r['rerank_score']} | Original Score: {r['score']}")
        print(f"Content: {r['content']}\n")


if __name__ == "__main__":
    main()
