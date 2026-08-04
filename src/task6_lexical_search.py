"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25. Nếu dùng phương pháp khác (TF-IDF, Elasticsearch,
Weaviate BM25 built-in), hãy giải thích cơ chế trong buổi demo → +5 bonus.

Cài đặt:
    pip install rank-bm25

BM25 hoạt động thế nào:
    - Term Frequency (TF): từ xuất hiện nhiều trong document → điểm cao
    - Inverse Document Frequency (IDF): từ hiếm → quan trọng hơn
    - Document length normalization: document dài không bị ưu tiên quá mức
    - Formula: score(q,d) = Σ IDF(qi) * (tf(qi,d) * (k1+1)) / (tf(qi,d) + k1*(1-b+b*|d|/avgdl))
    - k1=1.5 (term saturation), b=0.75 (length normalization)

Vì sao vẫn cần BM25 khi đã có dense retrieval (Task 5): embedding hay trượt ở
mã số, tên riêng, số tiền, viết tắt — ví dụ "COSC2429", "25.000.000 VND", "RMIT",
"KTX". BM25 khớp token nguyên văn nên bắt chính xác những trường hợp này.

Module này CHỈ ĐỌC ChromaDB (không upsert/delete/reset). Mọi lệnh test nằm trong
`if __name__ == "__main__":` để module import được từ Task khác mà không tự chạy.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

try:
    from src.task4_chunking_indexing import CHROMA_DIR, COLLECTION_NAME, get_collection
except ImportError:
    from task4_chunking_indexing import CHROMA_DIR, COLLECTION_NAME, get_collection  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).parent.parent
LOG_DIR = PROJECT_ROOT / "logs"

# BM25 tham số (khớp công thức nêu ở docstring đầu file):
#   k1 = độ bão hòa tần suất từ — tf cao hơn vẫn tăng điểm nhưng tăng chậm dần,
#        tránh 1 từ lặp lại 50 lần "áp đảo" điểm số một cách phi lý.
#   b  = mức chuẩn hóa theo độ dài văn bản — b=0 nghĩa là không chuẩn hóa (chunk
#        dài luôn lợi thế vì chứa nhiều token hơn), b=1 chuẩn hóa đầy đủ theo avgdl.
BM25_K1 = 1.5
BM25_B = 0.75

# Bonus: bật tách từ ghép tiếng Việt bằng underthesea (vd "học phí" → 1 token
# thay vì 2 token rời "học", "phí"), giúp BM25 khớp cụm từ chính xác hơn. Cần
# cài thêm `pip install underthesea` — không bắt buộc, tự fallback nếu thiếu.
USE_VIETNAMESE_TOKENIZER = False

TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
STOPWORDS = {
    "là", "và", "của", "các", "được", "cho", "này", "đó", "một", "có", "trong", "với", "khi",
    "để", "từ", "sẽ", "đã", "sẽ", "những", "theo", "về", "hay", "hoặc", "thì", "mà", "nếu",
    "the", "a", "an", "of", "is", "are", "to", "for", "in", "on", "at", "and", "or",
    "be", "was", "were", "this", "that", "with", "by", "as", "it",
}


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/lexical_search.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task6_lexical_search")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "lexical_search.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


logger = _setup_logger()


def load_corpus() -> list[dict[str, Any]]:
    """Load corpus TRỰC TIẾP từ ChromaDB — KHÔNG đọc lại .md từ data/standardized/.

    Bắt buộc dùng chung nguồn với Task 5 (semantic_search): nếu BM25 tính điểm
    trên đơn vị văn bản khác (file .md nguyên vẹn) trong khi dense tính trên
    chunk 800 ký tự đã index, hai nhánh sẽ chấm điểm trên 2 tập đơn vị văn bản
    khác nhau và không thể hợp nhất kết quả ở bước hybrid (Task sau).

    RÀNG BUỘC NGẦM quan trọng: thứ tự phần tử trả về ở đây được giữ nguyên khi
    đưa qua build_bm25_index() — chỉ số i trong list trả về của hàm này phải
    ánh xạ 1-1 với chỉ số i mà bm25.get_scores() dùng. build_bm25_index() có
    thể lọc bớt chunk rỗng nên nó trả về CẢ list corpus đã lọc kèm theo; mọi nơi
    tra cứu ngược từ index phải dùng đúng list đã lọc đó, không dùng list gốc.

    Returns:
        List of {'id': str, 'content': str, 'metadata': dict}

    Raises:
        RuntimeError: nếu collection chưa tồn tại (Task 4 chưa chạy) hoặc rỗng.
    """
    collection = get_collection()  # tự raise RuntimeError rõ nghĩa nếu Task 4 chưa chạy

    if collection.count() == 0:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' rỗng. Chưa chạy Task 4, hãy chạy "
            "`python src/task4_chunking_indexing.py` trước."
        )

    raw = collection.get(include=["documents", "metadatas"])
    return [
        {"id": doc_id, "content": content or "", "metadata": metadata or {}}
        for doc_id, content, metadata in zip(raw["ids"], raw["documents"], raw["metadatas"])
    ]


def tokenize(text: str) -> list[str]:
    """Tokenize văn bản cho BM25.

    KHÔNG dùng `.split()` trần vì:
    - Tiếng Việt/dấu câu dính liền token: "học phí." và "học phí" sẽ thành 2
      token khác nhau nếu chỉ split theo khoảng trắng.
    - Unicode có 2 cách tổ hợp dấu tiếng Việt (NFC/NFD) — cùng 1 chữ gõ khác
      cách sẽ không khớp nhau nếu không chuẩn hóa NFC trước.

    Xử lý: NFC-normalize → lowercase → tách token bằng regex `\\w+` (giữ chữ có
    dấu và chữ số, bỏ dấu câu) → loại stopword song ngữ → bỏ token 1 ký tự
    (trừ chữ số, vì "5" trong "học kỳ 5" vẫn có ý nghĩa).

    USE_VIETNAMESE_TOKENIZER=True (cần `underthesea`) sẽ tách từ ghép tiếng
    Việt thành 1 token thay vì tách rời từng âm tiết, giúp BM25 khớp đúng cụm
    từ hơn (vd "học phí" thay vì khớp rời "học" và "phí" ở 2 vị trí bất kỳ).
    """
    normalized = unicodedata.normalize("NFC", text).lower()

    if USE_VIETNAMESE_TOKENIZER:
        try:
            from underthesea import word_tokenize
            tokens = [t.replace(" ", "_") for t in word_tokenize(normalized)]
        except ImportError:
            tokens = TOKEN_RE.findall(normalized)
    else:
        tokens = TOKEN_RE.findall(normalized)

    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def build_bm25_index(corpus: list[dict[str, Any]]) -> tuple[BM25Okapi, list[dict[str, Any]]]:
    """
    Xây dựng BM25 index từ corpus.

    Bỏ qua chunk có nội dung rỗng SAU KHI tokenize (tránh làm nhiễu avgdl với
    các "document" độ dài 0). Vì việc lọc này thay đổi danh sách, hàm trả về
    CẢ bm25 index lẫn corpus đã lọc — nơi gọi phải dùng corpus đã lọc để tra
    cứu ngược từ index của get_scores(), không dùng corpus gốc truyền vào.

    Args:
        corpus: List of {'id': str, 'content': str, 'metadata': dict}

    Returns:
        (bm25_index, filtered_corpus) — 2 list có index ánh xạ 1-1 với nhau.
    """
    filtered_corpus: list[dict[str, Any]] = []
    tokenized_corpus: list[list[str]] = []
    for doc in corpus:
        tokens = tokenize(doc["content"])
        if not tokens:
            continue
        filtered_corpus.append(doc)
        tokenized_corpus.append(tokens)

    bm25 = BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)
    return bm25, filtered_corpus


_bm25_index: BM25Okapi | None = None
_bm25_corpus: list[dict[str, Any]] | None = None


def get_bm25_index() -> tuple[BM25Okapi, list[dict[str, Any]]]:
    """Singleton: dựng BM25 index đúng 1 lần, dùng lại cho mọi lần gọi lexical_search().

    Dựng lại toàn bộ index mỗi lần tìm kiếm sẽ lãng phí (phải tokenize + tính
    IDF cho cả corpus mỗi query), trong khi corpus của ta bất biến trong 1 lần
    chạy chương trình (ChromaDB chỉ đổi khi chạy lại Task 4).
    """
    global _bm25_index, _bm25_corpus
    if _bm25_index is None:
        corpus = load_corpus()
        t0 = time.perf_counter()
        _bm25_index, _bm25_corpus = build_bm25_index(corpus)
        build_ms = (time.perf_counter() - t0) * 1000
        n_dropped = len(corpus) - len(_bm25_corpus)
        logger.info(
            f"✓ Đã dựng BM25 index: {len(_bm25_corpus)} chunk "
            f"(bỏ {n_dropped} chunk rỗng sau tokenize) | avgdl={_bm25_index.avgdl:.1f} | {build_ms:.1f}ms"
        )
    return _bm25_index, _bm25_corpus


def _matches_filter(metadata: dict[str, Any], customer_role: str | None, category: str | None) -> bool:
    """Kiểm tra 1 chunk có khớp filter customer_role/category không.

    Lọc customer_role="buyer" hoặc "seller" nhận cả nhãn "both" (nội dung áp
    dụng chung cho cả 2 nhóm) — giống hệt cách Task 5 (semantic_search) lọc.
    """
    if customer_role:
        allowed = {customer_role, "both"} if customer_role in ("buyer", "seller") else {customer_role}
        if metadata.get("customer_role") not in allowed:
            return False
    if category and metadata.get("category") != category:
        return False
    return True


def lexical_search(
    query: str,
    top_k: int = 10,
    customer_role: str | None = None,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """
    Tìm kiếm từ khóa (sparse retrieval) sử dụng BM25.

    BM25 (thư viện rank-bm25) không hỗ trợ `where` filter như ChromaDB, nên thứ
    tự xử lý là: tính score trên TOÀN BỘ corpus trước → lọc theo metadata → sort
    → cắt top_k. Lọc trước khi sort (thay vì argsort-rồi-cắt-top_k-rồi-mới-lọc)
    để tránh trường hợp cắt top_k xong lọc metadata thì còn lại ít hơn top_k.

    Args:
        query: câu truy vấn (tiếng Việt hoặc tiếng Anh).
        top_k: số kết quả tối đa, phải > 0.
        customer_role: lọc "buyer" | "seller" | "both" | None.
        category: lọc "legal" | "news" | None.

    Returns:
        List of {
            'rank': int,
            'content': str,
            'score': float,             # BM25 thô (không chặn trên), làm tròn 4 chữ số
            'normalized_score': float,  # min-max về [0,1] TRÊN TẬP KẾT QUẢ TRẢ VỀ
            'metadata': dict,
        }
        Sorted theo score giảm dần. Chỉ giữ item có score > 0.

        LƯU Ý khi ghép hybrid ở Task sau: normalized_score chỉ có ý nghĩa SO
        SÁNH TRONG CÙNG 1 TRUY VẤN (min-max phụ thuộc chính tập kết quả hiện
        tại), KHÔNG so sánh được normalized_score giữa 2 truy vấn khác nhau, và
        cũng không cộng trực tiếp được với cosine similarity của Task 5 (thang
        đo khác nhau). Nên dùng Reciprocal Rank Fusion (RRF, dựa trên THỨ HẠNG
        chứ không dựa trên giá trị score) để hợp nhất 2 nhánh dense + lexical.
    """
    if not query or not query.strip():
        return []

    if top_k <= 0:
        raise ValueError(f"top_k phải > 0, hiện là {top_k}")

    bm25, corpus = get_bm25_index()

    query_tokens = tokenize(query)
    if not query_tokens:
        logger.warning(f'⚠ Query "{query}" không còn token nào sau khi lọc stopword — trả về [].')
        return []

    t0 = time.perf_counter()
    scores = bm25.get_scores(query_tokens)
    query_ms = (time.perf_counter() - t0) * 1000

    candidates: list[tuple[int, float]] = []
    for idx, score in enumerate(scores):
        if score <= 0:
            continue
        if not _matches_filter(corpus[idx]["metadata"], customer_role, category):
            continue
        candidates.append((idx, float(score)))

    candidates.sort(key=lambda item: item[1], reverse=True)
    candidates = candidates[:top_k]

    results: list[dict[str, Any]] = []
    if candidates:
        raw_scores = [s for _, s in candidates]
        lo, hi = min(raw_scores), max(raw_scores)
        span = hi - lo
        for rank, (idx, score) in enumerate(candidates, start=1):
            normalized = (score - lo) / span if span > 0 else 1.0
            doc = corpus[idx]
            results.append({
                "rank": rank,
                "content": doc["content"],
                "score": round(score, 4),
                "normalized_score": round(normalized, 4),
                "metadata": doc["metadata"],
            })

    logger.info(
        f'Query: "{query[:60]}" | tokens={query_tokens} | bm25_query={query_ms:.2f}ms | '
        f"results={len(results)} (top_k={top_k}, role={customer_role}, category={category})"
    )
    return results


def format_results(results: list[dict[str, Any]]) -> str:
    """In kết quả dạng bảng: rank | score | normalized_score | category | customer_role | source | 100 ký tự đầu."""
    if not results:
        return "  (không có kết quả)"

    header = f"  {'#':>3} {'Score':>8} {'Norm':>6} {'Category':<9} {'Role':<8} {'Source':<38} Content"
    lines = [header, "  " + "-" * 126]
    for r in results:
        meta = r["metadata"]
        preview = r["content"][:100].replace("\n", " ")
        lines.append(
            f"  {r['rank']:>3} {r['score']:>8.4f} {r['normalized_score']:>6.3f} "
            f"{meta.get('category', ''):<9} {meta.get('customer_role', ''):<8} {meta.get('source', ''):<38} {preview}"
        )
    return "\n".join(lines)


def _chunk_key(r: dict[str, Any]) -> str:
    """Khóa định danh 1 chunk — dùng để so overlap giữa kết quả BM25 và Semantic (Task 5)."""
    m = r["metadata"]
    return f"{m.get('doc_id')}::{m.get('category')}::{m.get('chunk_index')}"


if __name__ == "__main__":
    print("=" * 70)
    print(f"Task 6: Lexical Search (BM25) — collection={COLLECTION_NAME}")
    print(f"  ChromaDB: {CHROMA_DIR}")
    print("=" * 70)

    bm25, corpus = get_bm25_index()
    print(f"Tổng số chunk trong index: {len(corpus)} | avgdl={bm25.avgdl:.1f}")

    test_cases: list[tuple[str, dict[str, Any]]] = [
        ("tuition fee payment methods", {}),
        ("học phí phương thức thanh toán", {}),
        ("RMIT", {}),
        ("học bổng", {"category": "legal"}),
        ("đóng tiền học kỳ này thế nào", {}),
    ]

    bm25_by_query: dict[str, list[dict[str, Any]]] = {}
    for query, filters in test_cases:
        print(f'\nQuery: "{query}"  filters={filters or "(none)"}')
        results = lexical_search(query, top_k=5, **filters)
        print(format_results(results))
        bm25_by_query[query] = results

    # So sánh chéo với Task 5 (semantic_search) — dữ liệu để biện luận hybrid ở Task sau.
    try:
        try:
            from src.task5_semantic_search import format_results as format_semantic
            from src.task5_semantic_search import semantic_search
        except ImportError:
            from task5_semantic_search import format_results as format_semantic  # type: ignore[no-redef]
            from task5_semantic_search import semantic_search  # type: ignore[no-redef]

        for query in ["RMIT", "đóng tiền học kỳ này thế nào"]:
            print(f'\n{"=" * 70}\nSo sánh BM25 vs Semantic — Query: "{query}"')
            bm25_results = bm25_by_query[query]
            sem_results = semantic_search(query, top_k=5)

            print("\n[BM25]")
            print(format_results(bm25_results))
            print("\n[Semantic]")
            print(format_semantic(sem_results))

            bm25_keys = {_chunk_key(r) for r in bm25_results}
            sem_keys = {_chunk_key(r) for r in sem_results}
            overlap = bm25_keys & sem_keys
            if query == "RMIT":
                note = (
                    "tên riêng khớp token trực tiếp nên BM25 thường cho điểm rất rõ ràng; "
                    "semantic có thể trả kết quả loãng hơn vì 'RMIT' xuất hiện khắp corpus."
                )
            else:
                note = (
                    "câu diễn đạt khác từ trong tài liệu (không dùng đúng từ 'học phí', 'thanh toán') "
                    "nên BM25 dễ khớp kém/rỗng; đây chính là trường hợp cần dense retrieval."
                )
            print(f"  → Trùng {len(overlap)}/5 chunk giữa 2 phương pháp. {note}")
    except Exception as exc:  # noqa: BLE001 - phần so sánh chéo là bổ sung, lỗi không nên chặn phần chính
        print(f"\n⚠ Không so sánh được với Task 5: {exc}")
