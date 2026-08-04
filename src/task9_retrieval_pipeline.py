"""
Task 9 — Hybrid Retrieval Pipeline Module.

Kết hợp các phương pháp tìm kiếm:
1. Semantic Search (Task 5 - ChromaDB + sentence-transformers/all-MiniLM-L6-v2)
2. Lexical Search (Task 6 - BM25Okapi)
3. Weighted Fusion (dung hợp kết quả weighted 0.7 * semantic + 0.3 * normalized_bm25)
4. Reranking (Task 7 - Cross-Encoder Model)
5. Fallback PageIndex Search (Task 8 - Vectorless RAG)

QUYẾT ĐỊNH FALLBACK:
- Pipeline sử dụng điểm Cosine Similarity gốc lớn nhất từ Semantic Search (Task 5) để so sánh với score_threshold.
- LÝ DO KHÔNG SỬ DỤNG RRF ĐỂ QUYẾT ĐỊNH FALLBACK:
  Điểm RRF (Reciprocal Rank Fusion) chỉ phản ánh thứ hạng tương đối giữa các danh sách kết quả,
  chứa thông tin thứ tự chứ không phản ánh độ tương đồng tuyệt đối (absolute relevance score) của tài liệu.
  Với công thức RRF: RRF(d) = Σ 1 / (k + rank) với k = 60, điểm cao nhất của phần tử xếp thứ nhất luôn xấp xỉ
  1 / (60 + 1) ≈ 0.0164, bất kể tài liệu đó có thực sự liên quan đến câu hỏi hay không.
  Do đó, điểm RRF hoàn toàn không phù hợp để so sánh với một ngưỡng cố định (như score_threshold = 0.30).
  Thay vào đó, điểm Cosine Similarity từ Semantic Search nằm trong khoảng [0, 1] phản ánh trực tiếp
  mức độ tương đồng ngữ nghĩa thực tế.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

from src.task5_semantic_search import semantic_search
from src.task6_lexical_search import lexical_search
from src.reranker import rerank
from src.task8_pageindex import pageindex_search

# Logger Configuration
BASE_DIR = Path(__file__).parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("retrieval_pipeline")
logger.setLevel(logging.INFO)

if not logger.handlers:
    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setLevel(logging.INFO)
    c_format = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    c_handler.setFormatter(c_format)
    logger.addHandler(c_handler)

    f_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    f_handler.setLevel(logging.INFO)
    f_format = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    f_handler.setFormatter(f_format)
    logger.addHandler(f_handler)


def semantic_stage(query: str, top_k: int = 20) -> List[Dict[str, Any]]:
    """Thực thi giai đoạn Semantic Search sử dụng ChromaDB vector store.

    Args:
        query: Câu truy vấn của người dùng.
        top_k: Số lượng tài liệu tối đa cần lấy.

    Returns:
        List[Dict[str, Any]]: Danh sách các candidate thu được từ Semantic Search.
    """
    try:
        results = semantic_search(query=query, top_k=top_k)
        for r in results:
            r["retrieval_type"] = "semantic"
        return results
    except Exception as e:
        logger.error(f"Lỗi khi thực hiện Semantic Search: {e}")
        return []


def lexical_stage(query: str, top_k: int = 20) -> List[Dict[str, Any]]:
    """Thực thi giai đoạn Lexical Search sử dụng BM25Okapi index.

    Args:
        query: Câu truy vấn của người dùng.
        top_k: Số lượng tài liệu tối đa cần lấy.

    Returns:
        List[Dict[str, Any]]: Danh sách các candidate thu được từ Lexical Search.
    """
    try:
        results = lexical_search(query=query, top_k=top_k)
        for r in results:
            r["retrieval_type"] = "lexical"
        return results
    except Exception as e:
        logger.error(f"Lỗi khi thực hiện Lexical Search: {e}")
        return []


def merge_results(
    semantic_res: List[Dict[str, Any]],
    lexical_res: List[Dict[str, Any]],
    top_k: int = 20,
) -> List[Dict[str, Any]]:
    """Merge và dung hợp kết quả tìm kiếm bằng thuật toán Weighted Fusion.

    Công thức:
        final_score = 0.7 * semantic_score + 0.3 * normalized_bm25

    GIẢI THÍCH TRỌNG SỐ FUSION:
    - Semantic Retrieval (trọng số 0.7) mang nhiều thông tin ngữ nghĩa tổng thể (semantic context & intent),
      giúp tìm được các đoạn văn cùng ý nghĩa dù không dùng chung từ khóa.
    - BM25 Retrieval (trọng số 0.3) tăng cường recall cho các từ khóa chính xác (exact match keywords,
      mã môn học, tên riêng, thuật ngữ chuyên ngành).

    Args:
        semantic_res: Kết quả từ Semantic Search.
        lexical_res: Kết quả từ Lexical Search.
        top_k: Số lượng tài liệu tối đa sau khi dung hợp.

    Returns:
        List[Dict[str, Any]]: Danh sách candidates hợp nhất đã được tính lại score.
    """
    merged_map: Dict[str, Dict[str, Any]] = {}

    # Chuẩn hóa BM25 score về đoạn [0, 1]
    max_bm25 = max([r.get("score", 0.0) for r in lexical_res], default=1.0)
    if max_bm25 <= 0:
        max_bm25 = 1.0

    # Xử lý kết quả Semantic (weight = 0.7)
    for r in semantic_res:
        content_key = r.get("content", "").strip()
        if not content_key:
            continue
        
        sem_score = float(r.get("score", 0.0))
        item = r.copy()
        item["semantic_score"] = sem_score
        item["lexical_score"] = 0.0
        item["score"] = round(0.7 * sem_score, 4)
        merged_map[content_key] = item

    # Xử lý kết quả BM25 Lexical (weight = 0.3)
    for r in lexical_res:
        content_key = r.get("content", "").strip()
        if not content_key:
            continue
        
        bm25_score = float(r.get("score", 0.0))
        norm_bm25 = bm25_score / max_bm25

        if content_key in merged_map:
            merged_map[content_key]["lexical_score"] = bm25_score
            current_sem = merged_map[content_key]["semantic_score"]
            merged_map[content_key]["score"] = round(0.7 * current_sem + 0.3 * norm_bm25, 4)
        else:
            item = r.copy()
            item["semantic_score"] = 0.0
            item["lexical_score"] = bm25_score
            item["score"] = round(0.3 * norm_bm25, 4)
            merged_map[content_key] = item

    fused_list = list(merged_map.values())
    fused_list.sort(key=lambda x: x["score"], reverse=True)
    return fused_list[:top_k]


def rerank_results(
    query: str, candidates: List[Dict[str, Any]], top_k: int = 5
) -> List[Dict[str, Any]]:
    """Rerank các candidate thu được bằng mô hình Cross-Encoder.

    Args:
        query: Câu truy vấn của người dùng.
        candidates: Danh sách candidate cần re-score.
        top_k: Số lượng kết quả tốt nhất cần chọn.

    Returns:
        List[Dict[str, Any]]: Kết quả sau khi rerank.
    """
    if not candidates:
        return []
    return rerank(query=query, candidates=candidates, top_k=top_k)


def fallback_pageindex(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Giai đoạn Fallback sang PageIndex Vectorless Search khi thông tin ngữ nghĩa quá thấp.

    Args:
        query: Câu truy vấn của người dùng.
        top_k: Số lượng tài liệu cần lấy.

    Returns:
        List[Dict[str, Any]]: Kết quả tìm kiếm từ PageIndex.
    """
    logger.info("Using PageIndex...")
    return pageindex_search(query=query, top_k=top_k)


def retrieve(
    query: str,
    top_k: int = 5,
    score_threshold: float = 0.30,
) -> List[Dict[str, Any]]:
    """Thực thi pipeline tìm kiếm Hybrid RAG hoàn chỉnh.

    Luồng xử lý:
    1. Chạy Semantic Search (Task 5)
    2. Chạy Lexical Search (Task 6)
    3. Merge kết quả bằng Weighted Fusion (0.7 * Semantic + 0.3 * BM25)
    4. Rerank bằng mô hình Cross-Encoder (Task 7)
    5. Kiểm tra điểm Cosine Similarity lớn nhất từ Semantic Search:
       - Nếu top_semantic_similarity < score_threshold -> Kích hoạt Fallback sang PageIndex (Task 8)
       - Ngược lại -> Trả về kết quả sau Weighted Fusion + Reranking

    Args:
        query: Câu truy vấn của người dùng.
        top_k: Số lượng chunks kết quả cuối cùng cần trả về.
        score_threshold: Ngưỡng điểm Cosine Similarity tối thiểu để xem là tìm thấy context phù hợp.

    Returns:
        List[Dict[str, Any]]: Danh sách các chunks kết quả hoàn chỉnh có trường 'source': 'hybrid' hoặc 'pageindex'.
    """
    logger.info(f"=== KHỞI CHẠY RETRIEVAL PIPELINE ===")
    logger.info(f"Query: '{query}' | top_k: {top_k} | score_threshold: {score_threshold}")

    # Step 1: Semantic Search
    sem_results = semantic_stage(query=query, top_k=20)
    logger.info(f"Semantic Search: {len(sem_results)} results")

    # Step 2: Lexical Search
    lex_results = lexical_stage(query=query, top_k=20)
    logger.info(f"Lexical Search: {len(lex_results)} results")

    # Lấy điểm Cosine Similarity tuyệt đối lớn nhất từ Semantic Search làm tiêu chí Fallback
    top_semantic_similarity = (
        max([r.get("score", 0.0) for r in sem_results], default=0.0)
        if sem_results else 0.0
    )
    logger.info(f"Top semantic similarity: {top_semantic_similarity:.4f}")

    # Step 3: Weighted Fusion
    fusion_results = merge_results(sem_results, lex_results, top_k=20)
    logger.info(f"Fusion: {len(fusion_results)} results")

    # Step 4: Reranking
    reranked_results = rerank_results(query=query, candidates=fusion_results, top_k=top_k)
    logger.info(f"Reranking: {len(reranked_results)} results")

    # Đánh dấu nguồn gốc của kết quả hybrid
    for r in reranked_results:
        r["source"] = "hybrid"

    # Step 5: Check threshold & Fallback logic
    if top_semantic_similarity < score_threshold:
        logger.info(f"Fallback triggered: True")
        pageindex_results = fallback_pageindex(query=query, top_k=top_k)
        
        if pageindex_results:
            return pageindex_results
        
        # Nếu PageIndex không có kết quả, giữ lại kết quả reranked nếu có
        logger.warning("PageIndex không trả về kết quả. Sử dụng kết quả reranked tốt nhất làm fallback.")
        return reranked_results
    else:
        logger.info(f"Fallback triggered: False")
        return reranked_results


def main() -> None:
    """Hàm demo thử nghiệm cho Retrieval Pipeline."""
    test_queries = [
        "What are the tuition fee payment methods at RMIT?",
        "xyzabc123nonsensequery_for_fallback_test",
    ]

    for q in test_queries:
        print(f"\n==========================================")
        print(f"TRUY VẤN: {q}")
        print(f"==========================================")
        res = retrieve(query=q, top_k=3, score_threshold=0.30)
        for i, item in enumerate(res, 1):
            source = item.get("source", "unknown")
            score = item.get("rerank_score", item.get("score", 0.0))
            print(f"{i}. [{source.upper()} | Score: {score}] {item.get('content', '')[:100]}...")


if __name__ == "__main__":
    main()
