"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store đã index ở Task 4.

Yêu cầu:
    - Input: query string + top_k (+ filter customer_role/category, ngưỡng min_score)
    - Output: danh sách chunks có score, sorted descending
    - Dùng lại ĐÚNG model (bge-m3) và collection ("university_services_docs") ở Task 4

Module này chỉ ĐỌC ChromaDB — không upsert/delete/reset. Mọi lệnh test nằm trong
`if __name__ == "__main__":` để module import được từ Task khác mà không tự chạy.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

# Hỗ trợ cả 2 cách gọi: `python src/task5_semantic_search.py` (script — src/ nằm
# trong sys.path[0] nên import không-prefix) và `from src.task5_semantic_search
# import ...` (package — cần prefix `src.`).
try:
    from src.task4_chunking_indexing import (
        CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL,
        get_collection, get_embedding_model,
    )
except ImportError:
    from task4_chunking_indexing import (  # type: ignore[no-redef]
        CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL,
        get_collection, get_embedding_model,
    )

PROJECT_ROOT = Path(__file__).parent.parent
LOG_DIR = PROJECT_ROOT / "logs"


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/semantic_search.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task5_semantic_search")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "semantic_search.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


logger = _setup_logger()


def _build_where(customer_role: str | None, category: str | None) -> dict[str, Any] | None:
    """Xây `where` filter cho ChromaDB từ customer_role/category.

    Khi lọc customer_role="buyer" hoặc "seller", tự động gộp thêm nhãn "both"
    (nội dung áp dụng chung cho cả 2 nhóm) bằng `$in`. Không có filter nào thì
    trả None — Chroma báo lỗi nếu truyền where={}.
    """
    conditions: list[dict[str, Any]] = []
    if customer_role:
        if customer_role in ("buyer", "seller"):
            conditions.append({"customer_role": {"$in": [customer_role, "both"]}})
        else:
            conditions.append({"customer_role": customer_role})
    if category:
        conditions.append({"category": category})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def semantic_search(
    query: str,
    top_k: int = 10,
    customer_role: str | None = None,
    category: str | None = None,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Tìm kiếm ngữ nghĩa (dense retrieval) trên collection đã index ở Task 4.

    bge-m3 KHÔNG cần prefix cho query (khác bge-v1.5 cần "Represent this
    sentence..."), nên query được embed nguyên văn, có normalize_embeddings=True
    để khớp với cách các vector đã được index (nếu quên normalize, score sẽ lệch
    vì 1 bên là vector chuẩn hóa, 1 bên không).

    Với hnsw:space="cosine", Chroma trả về cosine DISTANCE trong [0, 2] (không
    phải similarity), nên 1 - distance thuộc [-1, 1] và chính là cosine
    similarity. `max(0.0, ...)` nén mọi kết quả ngược hướng (similarity âm) về 0
    — chấp nhận được cho lab, nhưng làm mất thông tin "đối nghịch ngữ nghĩa" nên
    trường `distance` gốc vẫn được giữ trong output để debug/đánh giá sau này.

    Args:
        query: câu truy vấn (tiếng Việt hoặc tiếng Anh — bge-m3 multilingual).
        top_k: số kết quả tối đa, phải > 0.
        customer_role: lọc "buyer" | "seller" | "both" | None.
        category: lọc "legal" | "news" | None.
        min_score: bỏ kết quả có score < ngưỡng này.

    Returns:
        List[{'rank', 'content', 'score', 'distance', 'metadata'}], sort theo
        score giảm dần, rank gán SAU khi đã sort + lọc min_score + cắt top_k.
        Trả [] nếu query rỗng, collection rỗng, hoặc lỗi truy vấn (không raise).
    """
    if not query or not query.strip():
        return []

    if top_k <= 0:
        raise ValueError(f"top_k phải > 0, hiện là {top_k}")

    try:
        collection = get_collection()
    except RuntimeError as exc:
        logger.error(str(exc))
        return []

    count = collection.count()
    if count == 0:
        logger.warning(
            "⚠ Collection rỗng — hãy chạy `python src/task4_chunking_indexing.py --reset` trước khi search."
        )
        return []

    where = _build_where(customer_role, category)

    model = get_embedding_model()
    t_embed_start = time.perf_counter()
    query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()
    embed_ms = (time.perf_counter() - t_embed_start) * 1000

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, count),  # top_k > count: Chroma tự trả ít hơn, không crash
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        query_kwargs["where"] = where

    t_query_start = time.perf_counter()
    try:
        raw = collection.query(**query_kwargs)
    except Exception as exc:  # noqa: BLE001 - không để exception nổi lên, trả [] và log lỗi
        logger.error(f"✗ Lỗi truy vấn Chroma cho query \"{query[:60]}\": {exc}")
        return []
    query_ms = (time.perf_counter() - t_query_start) * 1000

    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    scored: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        score = round(max(0.0, 1.0 - dist), 4)
        if score < min_score:
            continue
        scored.append({"content": doc, "score": score, "distance": dist, "metadata": meta})

    scored.sort(key=lambda r: r["score"], reverse=True)
    scored = scored[:top_k]
    results = [
        {"rank": i, "content": r["content"], "score": r["score"], "distance": r["distance"], "metadata": r["metadata"]}
        for i, r in enumerate(scored, start=1)
    ]

    logger.info(
        f'Query: "{query[:60]}" | embed={embed_ms:.1f}ms | chroma_query={query_ms:.1f}ms | '
        f"results={len(results)} (top_k={top_k}, role={customer_role}, category={category}, min_score={min_score})"
    )
    return results


def format_results(results: list[dict[str, Any]]) -> str:
    """In kết quả dạng bảng dễ đọc: rank | score | category | customer_role | source | 100 ký tự đầu content."""
    if not results:
        return "  (không có kết quả)"

    header = f"  {'#':>3} {'Score':>7} {'Category':<9} {'Role':<8} {'Source':<38} Content"
    lines = [header, "  " + "-" * 118]
    for r in results:
        meta = r["metadata"]
        preview = r["content"][:100].replace("\n", " ")
        lines.append(
            f"  {r['rank']:>3} {r['score']:>7.4f} {meta.get('category', ''):<9} "
            f"{meta.get('customer_role', ''):<8} {meta.get('source', ''):<38} {preview}"
        )
    return "\n".join(lines)


def _chunk_key(r: dict[str, Any]) -> str:
    """Khóa định danh 1 chunk (doc_id::category::chunk_index) — dùng để so overlap giữa 2 tập kết quả."""
    m = r["metadata"]
    return f"{m.get('doc_id')}::{m.get('category')}::{m.get('chunk_index')}"


if __name__ == "__main__":
    print("=" * 70)
    print(f"Task 5: Semantic Search — model={EMBEDDING_MODEL}, collection={COLLECTION_NAME}")
    print(f"  ChromaDB: {CHROMA_DIR}")
    print("=" * 70)

    test_cases: list[tuple[str, dict[str, Any]]] = [
        ("what is the tuition fee", {}),
        ("học phí một học kỳ bao nhiêu tiền", {}),
        ("điều kiện xét học bổng", {"category": "legal"}),
        ("quy trình xét duyệt của nhà trường", {"customer_role": "seller"}),
        ("cách mượn sách thư viện", {"customer_role": "buyer"}),
    ]
    noise_query = "công thức nấu phở"

    all_results: list[list[dict[str, Any]]] = []
    for query, filters in test_cases:
        print(f'\nQuery: "{query}"  filters={filters or "(none)"}')
        results = semantic_search(query, top_k=5, **filters)
        print(format_results(results))
        all_results.append(results)

    # So sánh câu 1 (EN) và câu 2 (VI, cùng ý nghĩa) — bge-m3 multilingual nên
    # top result nên trùng/gần trùng nhau.
    en_keys = {_chunk_key(r) for r in all_results[0]}
    vi_keys = {_chunk_key(r) for r in all_results[1]}
    overlap = en_keys & vi_keys
    print(
        f"\nSo sánh EN vs VI (cùng ý 'học phí'): trùng {len(overlap)}/{len(en_keys)} "
        f"chunk trong top-5 → {'bge-m3 multilingual hoạt động tốt' if overlap else 'KHÔNG trùng chunk nào — kiểm tra lại'}."
    )

    print(f'\nTruy vấn nhiễu: "{noise_query}"')
    noise_results = semantic_search(noise_query, top_k=5)
    print(format_results(noise_results))

    real_scores = [r["score"] for results in all_results for r in results]
    noise_scores = [r["score"] for r in noise_results]
    if real_scores and noise_scores:
        min_real, max_noise = min(real_scores), max(noise_scores)
        suggested = round((min_real + max_noise) / 2, 3)
        print(
            f"\nKhoảng cách score: real queries min={min_real:.4f} | noise query max={max_noise:.4f} "
            f"→ đề xuất min_score ≈ {suggested} cho RAG ở task sau (giữa 2 mốc trên)."
        )
