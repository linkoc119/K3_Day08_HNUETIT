"""
Task 6 — Lexical Search Module (BM25).

Module thực hiện Lexical Search (từ khóa chính xác) sử dụng thuật toán BM25
thông qua thư viện rank-bm25. Dữ liệu được đọc từ data/standardized/ và được
tokenized bằng phương pháp đơn giản text.lower().split().
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# Paths
BASE_DIR = Path(__file__).parent.parent
STANDARDIZED_DIR = BASE_DIR / "data" / "standardized"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

# Global lazy cache for BM25 index
_BM25_INDEX: Tuple[Any, List[Dict[str, Any]]] = (None, [])

# Configure logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("task6_lexical_search")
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


def load_documents(data_dir: Path = STANDARDIZED_DIR) -> List[Dict[str, Any]]:
    """Duyệt đệ quy nạp toàn bộ các file Markdown (.md) và tách thành các đoạn (chunks).

    Args:
        data_dir: Thư mục lưu trữ dữ liệu Markdown đã chuẩn hóa.

    Returns:
        List[Dict[str, Any]]: Danh sách các chunk tài liệu phục vụ lập chỉ mục BM25.
    """
    if not data_dir.exists():
        logger.warning(f"Thư mục không tồn tại: {data_dir}")
        return []

    md_files = [f for f in data_dir.rglob("*.md") if f.is_file() and not f.name.startswith(".")]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    chunks: List[Dict[str, Any]] = []

    for filepath in md_files:
        try:
            content = filepath.read_text(encoding="utf-8").strip()
            if not content:
                continue

            rel_path = str(filepath.relative_to(data_dir))
            raw_splits = splitter.split_text(content)
            doc_stem = filepath.stem

            for idx, split_text in enumerate(raw_splits):
                chunks.append(
                    {
                        "content": split_text,
                        "metadata": {
                            "document_name": filepath.name,
                            "relative_path": rel_path,
                            "source": str(filepath),
                            "chunk_id": f"{doc_stem}_chunk_{idx:03d}",
                            "chunk_index": idx,
                        },
                        "document_name": filepath.name,
                        "source": str(filepath),
                    }
                )
        except Exception as e:
            logger.error(f"Lỗi khi nạp file {filepath}: {e}")

    logger.info(f"Đã nạp {len(chunks)} chunks từ {len(md_files)} file Markdown cho BM25.")
    return chunks


def build_bm25_index(chunks: List[Dict[str, Any]]) -> Tuple[BM25Okapi, List[Dict[str, Any]]]:
    """Xây dựng chỉ mục BM25 trong bộ nhớ từ danh sách các chunks.

    Args:
        chunks: Danh sách các chunks tài liệu.

    Returns:
        Tuple[BM25Okapi, List[Dict[str, Any]]]: Đối tượng chỉ mục BM25 và danh sách chunks tương ứng.
    """
    if not chunks:
        logger.warning("Danh sách chunks rỗng, không thể xây dựng BM25 index.")
        return None, []

    # Tokenization đơn giản: text.lower().split()
    tokenized_corpus = [c["content"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    logger.info(f"✓ Đã khởi tạo chỉ mục BM25 thành công cho {len(chunks)} chunks.")
    return bm25, chunks


def _get_or_build_index() -> Tuple[BM25Okapi, List[Dict[str, Any]]]:
    """Lấy hoặc tự động khởi tạo chỉ mục BM25 (lazy-loaded)."""
    global _BM25_INDEX
    bm25, chunks = _BM25_INDEX
    if bm25 is None or not chunks:
        loaded_chunks = load_documents()
        bm25, chunks = build_bm25_index(loaded_chunks)
        _BM25_INDEX = (bm25, chunks)
    return _BM25_INDEX


def lexical_search(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """Thực hiện tìm kiếm lexical search bằng thuật toán BM25.

    Args:
        query: Chuỗi từ khóa tìm kiếm.
        top_k: Số lượng kết quả tối đa cần trả về.

    Returns:
        List[Dict[str, Any]]: Danh sách kết quả chứa content, score, metadata, document_name, source
        được sắp xếp theo điểm BM25 giảm dần.
    """
    if not query.strip():
        return []

    bm25, chunks = _get_or_build_index()
    if bm25 is None or not chunks:
        return []

    # Tokenize query bằng text.lower().split()
    tokenized_query = query.lower().split()
    doc_scores = bm25.get_scores(tokenized_query)

    results: List[Dict[str, Any]] = []

    for idx, score in enumerate(doc_scores):
        if score > 0:
            chunk = chunks[idx]
            results.append(
                {
                    "content": chunk["content"],
                    "score": round(float(score), 4),
                    "metadata": chunk["metadata"],
                    "document_name": chunk["document_name"],
                    "source": chunk["source"],
                }
            )

    # Nếu không có item nào có score > 0, lấy top_k item mặc định có score = 0.0 để phù hợp giao diện
    if not results:
        for idx in range(min(top_k, len(chunks))):
            chunk = chunks[idx]
            results.append(
                {
                    "content": chunk["content"],
                    "score": 0.0,
                    "metadata": chunk["metadata"],
                    "document_name": chunk["document_name"],
                    "source": chunk["source"],
                }
            )

    # Sắp xếp giảm dần theo điểm BM25
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def pretty_print_results(results: List[Dict[str, Any]]) -> None:
    """In kết quả BM25 Lexical Search ra terminal.

    Args:
        results: Danh sách kết quả từ lexical_search.
    """
    print("\n" + "=" * 70)
    print(f"=== BM25 LEXICAL SEARCH RESULTS (Total: {len(results)}) ===")
    print("=" * 70)

    for idx, res in enumerate(results, 1):
        print(f"\n[{idx}] BM25 Score: {res['score']:.4f} | Doc: {res['document_name']}")
        print(f"    Source: {res['source']}")
        print("    " + "-" * 60)
        content_preview = res["content"][:250].replace("\n", " ")
        print(f"    Content: {content_preview}...")
    print("=" * 70 + "\n")


def main() -> None:
    """Hàm chạy thử nghiệm tìm kiếm BM25 từ terminal."""
    print("=== Task 6: BM25 Lexical Search CLI ===")
    print("Gõ 'exit' hoặc 'quit' để thoát.")

    while True:
        try:
            query = input("\nNhập từ khóa tìm kiếm BM25: ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit"):
                break

            results = lexical_search(query, top_k=5)
            pretty_print_results(results)
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Lỗi khi tìm kiếm BM25: {e}")


if __name__ == "__main__":
    main()
