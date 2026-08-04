"""
Task 8 — PageIndex Vectorless RAG Module.

Thực thi Vectorless Retrieval sử dụng PageIndex SDK (pageindex.ai).
PageIndex cho phép tìm kiếm tài liệu dựa trên cấu trúc phân cấp (structural understanding)
mà không cần đến Vector Store hay Embedding Model truyền thống.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

# Logger configuration
BASE_DIR = Path(__file__).parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"
STANDARDIZED_DIR = BASE_DIR / "data" / "standardized"
STATE_FILE = BASE_DIR / "data" / "pageindex_state.json"

LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("pageindex")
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

PAGEINDEX_API_KEY: str = os.getenv("PAGEINDEX_API_KEY", "")


def load_documents() -> List[Path]:
    """Tải danh sách đường dẫn các tài liệu Markdown chuẩn hóa trong data/standardized/.

    Returns:
        List[Path]: Danh sách các file .md tìm thấy.
    """
    if not STANDARDIZED_DIR.exists():
        logger.warning(f"Thư mục không tồn tại: {STANDARDIZED_DIR}")
        return []
    md_files = sorted(list(STANDARDIZED_DIR.rglob("*.md")))
    logger.info(f"Tìm thấy {len(md_files)} tài liệu Markdown trong {STANDARDIZED_DIR}")
    return md_files


def _load_upload_state() -> Dict[str, str]:
    """Nạp trạng thái upload từ file JSON lưu trữ cục bộ.

    Returns:
        Dict[str, str]: Mapping từ filename -> doc_id.
    """
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Không thể nạp file trạng thái PageIndex: {e}")
    return {}


def _save_upload_state(state: Dict[str, str]) -> None:
    """Lưu trạng thái doc_id lên đĩa để tránh upload lặp lại.

    Args:
        state: Dict mapping filename -> doc_id.
    """
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Lỗi khi lưu file trạng thái PageIndex: {e}")


def upload_documents() -> Dict[str, str]:
    """Upload toàn bộ tài liệu Markdown chưa tồn tại lên PageIndex.

    Đồng bộ và ghi nhận các tài liệu mới xuất hiện.

    Returns:
        Dict[str, str]: Trạng thái upload gồm {filename: doc_id}.
    """
    api_key = os.getenv("PAGEINDEX_API_KEY", PAGEINDEX_API_KEY)
    if not api_key:
        logger.warning("PAGEINDEX_API_KEY không được thiết lập. Bỏ qua bước upload.")
        return {}

    state = _load_upload_state()
    files = load_documents()

    try:
        from pageindex.client import PageIndexClient
        client = PageIndexClient(api_key=api_key)
    except Exception as e:
        logger.error(f"Không thể khởi tạo PageIndexClient: {e}")
        return state

    uploaded_count = 0
    for file_path in files:
        filename = file_path.name
        if filename in state:
            logger.info(f"Tài liệu đã tồn tại trên PageIndex: {filename} (Doc ID: {state[filename]})")
            continue

        try:
            logger.info(f"Đang upload tài liệu lên PageIndex: {filename}")
            # Gọi API submit_document
            resp = client.submit_document(str(file_path))
            doc_id = resp.get("doc_id") or resp.get("id") or f"pageindex_doc_{len(state)+1}"
            state[filename] = doc_id
            uploaded_count += 1
            logger.info(f"✓ Upload thành công: {filename} -> {doc_id}")
        except Exception as e:
            logger.error(f"Lỗi khi upload {filename} lên PageIndex: {e}")

    if uploaded_count > 0:
        _save_upload_state(state)
        logger.info(f"Đã upload đồng bộ thành công {uploaded_count} tài liệu mới lên PageIndex.")

    return state


def pageindex_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Vectorless retrieval sử dụng PageIndex API.

    Nhận câu truy vấn và trả về danh sách kết quả gồm:
    - content: Nội dung văn bản
    - score: Điểm tương đồng/thứ hạng
    - metadata: Thông tin bổ sung
    - source: 'pageindex'
    - document_name: Tên tài liệu gốc

    Args:
        query: Câu truy vấn của người dùng.
        top_k: Số lượng kết quả tối đa trả về.

    Returns:
        List[Dict[str, Any]]: Danh sách các chunks kết quả hoặc [] nếu không có dữ liệu / phát sinh lỗi.
    """
    api_key = os.getenv("PAGEINDEX_API_KEY", PAGEINDEX_API_KEY)
    if not api_key:
        logger.warning("PAGEINDEX_API_KEY chưa được thiết lập. Trả về kết quả rỗng cho PageIndex fallback.")
        return []

    try:
        from pageindex.client import PageIndexClient
        client = PageIndexClient(api_key=api_key)
        state = _load_upload_state()

        logger.info(f"Đang thực hiện PageIndex Vectorless Search cho query: '{query}'")
        
        # Nếu chưa có doc_id nào được lưu, thử upload trước
        if not state:
            state = upload_documents()

        results: List[Dict[str, Any]] = []

        # Truy vấn qua PageIndex cho các tài liệu
        for filename, doc_id in state.items():
            try:
                resp = client.submit_query(doc_id=doc_id, query=query)
                retrieval_id = resp.get("retrieval_id") or resp.get("id")

                if retrieval_id:
                    # Lấy kết quả retrieval
                    retrieval = client.get_retrieval(retrieval_id)
                    retrieved_nodes = retrieval.get("retrieved_nodes", [])

                    for node_idx, node in enumerate(retrieved_nodes):
                        relevant_contents = node.get("relevant_contents", [])
                        for group in relevant_contents:
                            for item in group:
                                content_text = item.get("relevant_content", "")
                                if content_text:
                                    # Điểm số suy ra từ thứ hạng rank
                                    rank_score = round(1.0 / (1.0 + len(results)), 4)
                                    results.append({
                                        "content": content_text,
                                        "score": rank_score,
                                        "metadata": {
                                            "section": item.get("section_title", ""),
                                            "doc_id": doc_id,
                                            "source": filename,
                                        },
                                        "source": "pageindex",
                                        "document_name": filename,
                                    })
            except Exception as doc_err:
                logger.debug(f"Bỏ qua doc_id {doc_id} do lỗi: {doc_err}")

        # Sắp xếp và lấy top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        top_results = results[:top_k]
        logger.info(f"PageIndex Search trả về {len(top_results)} kết quả.")
        return top_results

    except Exception as e:
        logger.error(f"Ngoại lệ khi thực hiện PageIndex Search: {e}")
        return []


def main() -> None:
    """Hàm chạy thử nghiệm độc lập cho Task 8."""
    print("=== TASK 8: PAGEINDEX VECTORLESS RAG ===")
    docs = load_documents()
    print(f"Số tài liệu tìm thấy: {len(docs)}")

    if not os.getenv("PAGEINDEX_API_KEY"):
        print("⚠ Chú ý: PAGEINDEX_API_KEY chưa thiết lập trong .env")
    
    res = pageindex_search("tuition fee payment options", top_k=3)
    print(f"Kết quả tìm kiếm: {len(res)} chunks")


if __name__ == "__main__":
    main()
