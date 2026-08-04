"""
Task 5 — Semantic Search Module.

Module thực hiện Dense Retrieval (Semantic Search) trực tiếp trên ChromaDB
bằng mô hình embedding sentence-transformers/all-MiniLM-L6-v2.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME: str = "rag_documents"

# Paths
BASE_DIR = Path(__file__).parent.parent
CHROMA_DIR = BASE_DIR / "chroma_db"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

# Global lazy-loaded embedding model instance to optimize speed
_EMBED_MODEL = None

# Configure logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("task5_semantic_search")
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


def _get_embedding_model():
    """Lazy load SentenceTransformer model."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer

        logger.info(f"Đang nạp mô hình embedding: {EMBEDDING_MODEL_NAME}")
        _EMBED_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _EMBED_MODEL


def load_vector_store() -> Any:
    """Nạp ChromaDB PersistentClient và trả về Collection rag_documents.

    Returns:
        Any: Collection ChromaDB.
    """
    import chromadb

    if not CHROMA_DIR.exists():
        logger.error(f"ChromaDB directory không tồn tại tại: {CHROMA_DIR}. Hãy chạy Task 4 trước!")
        raise FileNotFoundError(f"ChromaDB not found at {CHROMA_DIR}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    return collection


def embed_query(query: str) -> List[float]:
    """Tạo vector embedding 384 chiều cho chuỗi truy vấn.

    Args:
        query: Chuỗi truy vấn của người dùng.

    Returns:
        List[float]: Vector embedding.
    """
    model = _get_embedding_model()
    embedding = model.encode(query, convert_to_numpy=True)
    return embedding.tolist()


def semantic_search(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """Thực hiện tìm kiếm ngữ nghĩa (semantic search) trên ChromaDB.

    Args:
        query: Chuỗi câu hỏi / tìm kiếm.
        top_k: Số lượng kết quả tốt nhất cần lấy về.

    Returns:
        List[Dict[str, Any]]: Danh sách kết quả được sắp xếp theo score giảm dần.
        Mỗi dict gồm: content, score, metadata, document_name, source, chunk_id.
    """
    if not query.strip():
        return []

    try:
        collection = load_vector_store()
    except Exception as e:
        logger.error(f"Không thể nạp vector store: {e}")
        return []

    query_vec = embed_query(query)

    # Query ChromaDB collection
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    if not results or not results.get("documents") or not results["documents"][0]:
        return []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    items: List[Dict[str, Any]] = []

    for doc_text, meta, dist in zip(documents, metadatas, distances):
        # ChromaDB distance với cosine space: cosine_distance = 1 - cosine_similarity
        # similarity score = max(0.0, 1.0 - distance)
        similarity_score = max(0.0, float(1.0 - dist))

        item = {
            "content": doc_text,
            "score": round(similarity_score, 4),
            "metadata": meta,
            "document_name": meta.get("document_name", "Unknown"),
            "source": meta.get("source", "Unknown"),
            "chunk_id": meta.get("chunk_id", "Unknown"),
        }
        items.append(item)

    # Sort descending by similarity score
    items.sort(key=lambda x: x["score"], reverse=True)
    return items[:top_k]


def pretty_print_results(results: List[Dict[str, Any]]) -> None:
    """In định dạng đẹp danh sách kết quả semantic search ra terminal.

    Args:
        results: Danh sách kết quả từ semantic_search.
    """
    print("\n" + "=" * 70)
    print(f"=== SEMANTIC SEARCH RESULTS (Total: {len(results)}) ===")
    print("=" * 70)

    for idx, res in enumerate(results, 1):
        print(f"\n[{idx}] Score: {res['score']:.4f} | Chunk ID: {res['chunk_id']} | Doc: {res['document_name']}")
        print(f"    Source: {res['source']}")
        print("    " + "-" * 60)
        content_preview = res['content'][:250].replace("\n", " ")
        print(f"    Content: {content_preview}...")
    print("=" * 70 + "\n")


def main() -> None:
    """Hàm chạy thử nghiệm tương tác từ terminal cho Semantic Search."""
    print("=== Task 5: Semantic Search CLI ===")
    print("Gõ 'exit' hoặc 'quit' để thoát.")

    while True:
        try:
            query = input("\nNhập câu hỏi tìm kiếm: ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit"):
                break

            results = semantic_search(query, top_k=5)
            pretty_print_results(results)
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Lỗi khi tìm kiếm: {e}")


if __name__ == "__main__":
    main()
