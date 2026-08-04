"""
Task 4 — Chunking & Indexing toàn bộ tài liệu Markdown vào ChromaDB.

Module đọc toàn bộ tài liệu Markdown (.md) trong thư mục data/standardized/,
sử dụng RecursiveCharacterTextSplitter để phân đoạn (chunking),
tạo vector embedding bằng sentence-transformers/all-MiniLM-L6-v2,
và index toàn bộ dữ liệu vào ChromaDB tại thư mục chroma_db/.

Giải thích cấu hình:
- Chunking strategy: RecursiveCharacterTextSplitter
  + chunk_size = 1000: Kích thước 1000 ký tự đủ lớn để giữ trọn vẹn ngữ cảnh đoạn văn và thông tin chính sách/thông báo đại học, đồng thời phù hợp với giới hạn ngữ cảnh của các embedding model.
  + chunk_overlap = 200: Overlap 200 ký tự giúp giảm nguy cơ mất mát thông tin hoặc đứt gãy câu/ngữ cảnh ở ranh giới giữa các chunk liên tiếp.
  + Lý do chọn: Đây là splitter mặc định, ổn định, hoạt động tốt trên nhiều loại tài liệu (đặc biệt là Markdown với tiêu đề và đoạn văn), bảo toàn ngữ cảnh tự nhiên.

- Embedding model: sentence-transformers/all-MiniLM-L6-v2
  + Embedding dimension: 384
  + Lý do chọn: Mô hình nhẹ (lightweight), tốc độ suy luận nhanh, hoàn toàn miễn phí, hỗ trợ tìm kiếm ngữ nghĩa tốt, tối ưu cho các hệ thống RAG cỡ nhỏ và bài học/demo.

- Vector Store: ChromaDB
  + Thư mục lưu trữ: chroma_db/ (local persistent storage)
  + Metric: Cosine similarity
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Model & Chunking Configurations
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int = 384
COLLECTION_NAME: str = "rag_documents"

# Paths
BASE_DIR = Path(__file__).parent.parent
STANDARDIZED_DIR = BASE_DIR / "data" / "standardized"
CHROMA_DIR = BASE_DIR / "chroma_db"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

# Configure logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("task4_chunk_and_index")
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
    """Duyệt đệ quy đọc toàn bộ các file Markdown (.md) từ data_dir.

    Args:
        data_dir: Đường dẫn tới thư mục chứa dữ liệu Markdown đã chuẩn hóa.

    Returns:
        List[Dict[str, Any]]: Danh sách tài liệu thô chứa nội dung và thông tin vị trí.
    """
    if not data_dir.exists():
        logger.warning(f"Thư mục tài liệu không tồn tại: {data_dir}")
        return []

    documents: List[Dict[str, Any]] = []
    # Duyệt đệ quy tất cả các file .md
    md_files = [f for f in data_dir.rglob("*.md") if f.is_file() and not f.name.startswith(".")]

    logger.info(f"Tìm thấy {len(md_files)} file Markdown trong {data_dir}")

    for filepath in md_files:
        try:
            content = filepath.read_text(encoding="utf-8").strip()
            if not content:
                logger.warning(f"Bỏ qua file rỗng: {filepath.name}")
                continue

            rel_path = str(filepath.relative_to(data_dir))
            documents.append(
                {
                    "content": content,
                    "source": str(filepath),
                    "relative_path": rel_path,
                    "document_name": filepath.name,
                }
            )
        except Exception as e:
            logger.error(f"Lỗi khi đọc file {filepath}: {e}")

    logger.info(f"Đã nạp thành công {len(documents)} tài liệu.")
    return documents


def split_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Phân đoạn (chunking) tài liệu bằng RecursiveCharacterTextSplitter.

    Args:
        documents: Danh sách tài liệu thô.

    Returns:
        List[Dict[str, Any]]: Danh sách các chunk có chứa metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks: List[Dict[str, Any]] = []

    for doc in documents:
        raw_chunks = splitter.split_text(doc["content"])
        doc_stem = Path(doc["document_name"]).stem

        for idx, chunk_text in enumerate(raw_chunks):
            chunk_id = f"{doc_stem}_chunk_{idx:03d}"
            chunks.append(
                {
                    "content": chunk_text,
                    "metadata": {
                        "chunk_id": chunk_id,
                        "chunk_index": idx,
                        "document_name": doc["document_name"],
                        "relative_path": doc["relative_path"],
                        "source": doc["source"],
                    },
                }
            )

    logger.info(f"Đã tạo {len(chunks)} chunks từ {len(documents)} tài liệu (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks


def chunk_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Alias tương thích với test suite."""
    return split_documents(documents)


def build_embeddings(chunk_texts: List[str]) -> List[List[float]]:
    """Tạo vector embeddings bằng sentence-transformers/all-MiniLM-L6-v2.

    Args:
        chunk_texts: Danh sách chuỗi văn bản cần embed.

    Returns:
        List[List[float]]: Danh sách các vector embedding 384 chiều.
    """
    from sentence_transformers import SentenceTransformer

    logger.info(f"Đang tạo vector embeddings bằng mô hình: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(chunk_texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()


def build_vector_store(chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> Any:
    """Lưu trữ vector embeddings và metadata vào ChromaDB.

    Args:
        chunks: Danh sách các chunks kèm metadata.
        embeddings: Danh sách các vector embedding tương ứng.

    Returns:
        Any: ChromaDB Collection object.
    """
    import chromadb

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Tạo hoặc lấy collection sẵn có
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Đưa các chunk vào ChromaDB theo lô (batching)
    ids = [c["metadata"]["chunk_id"] for c in chunks]
    documents = [c["content"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    batch_size = 100
    total = len(chunks)

    for i in range(0, total, batch_size):
        batch_ids = ids[i : i + batch_size]
        batch_docs = documents[i : i + batch_size]
        batch_meta = metadatas[i : i + batch_size]
        batch_emb = embeddings[i : i + batch_size]

        collection.upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta,
            embeddings=batch_emb,
        )

    logger.info(f"✓ Đã index thành công {collection.count()} vectors vào ChromaDB tại: {CHROMA_DIR}")
    return collection


def index_documents(data_dir: Path = STANDARDIZED_DIR) -> int:
    """Quy trình hoàn chỉnh: Load docs -> Chunk -> Embed -> Index vào ChromaDB.

    Args:
        data_dir: Đường dẫn thư mục dữ liệu đầu vào.

    Returns:
        int: Tổng số vector đã được index thành công.
    """
    logger.info("=== Khởi chạy Task 4: Chunking & Indexing ===")
    docs = load_documents(data_dir)
    if not docs:
        logger.warning("Không có tài liệu nào để index!")
        return 0

    chunks = split_documents(docs)
    chunk_texts = [c["content"] for c in chunks]

    embeddings = build_embeddings(chunk_texts)
    collection = build_vector_store(chunks, embeddings)

    vector_count = collection.count()

    # In thống kê tổng kết
    summary_lines = [
        "",
        "========== TASK 4 INDEXING SUMMARY ==========",
        f"Số lượng documents       : {len(docs)}",
        f"Số lượng chunks          : {len(chunks)}",
        f"Chunk size               : {CHUNK_SIZE}",
        f"Chunk overlap            : {CHUNK_OVERLAP}",
        f"Embedding model          : {EMBEDDING_MODEL_NAME}",
        f"Embedding dimension      : {EMBEDDING_DIMENSION}",
        f"Số vector đã index       : {vector_count}",
        f"Vị trí lưu ChromaDB      : {CHROMA_DIR}",
        "=============================================",
        "",
    ]
    summary_text = "\n".join(summary_lines)
    logger.info(summary_text)
    print(summary_text)

    return vector_count


def main() -> None:
    """Hàm thực thi chính của Task 4."""
    index_documents()


if __name__ == "__main__":
    main()
