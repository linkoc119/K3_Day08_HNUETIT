"""
Task 4 — Chunking & Indexing vào Vector Store.

Hướng dẫn:
    1. Đọc toàn bộ markdown files từ data/standardized/
    2. Chọn 1 chunking strategy (giải thích lý do)
    3. Chọn 1 embedding model (giải thích lý do)
    4. Index vào vector store (ChromaDB khuyến cáo — đơn giản, local, không cần Docker)

Chunking options (langchain-text-splitters):
    - RecursiveCharacterTextSplitter: an toàn, phổ biến
    - MarkdownHeaderTextSplitter: tốt cho file có heading
    - SemanticChunker: dùng embedding để tách (nâng cao)

Embedding model options:
    - sentence-transformers/all-MiniLM-L6-v2 (384 dim, nhẹ)
    - BAAI/bge-m3 (1024 dim, multilingual, tốt cho cả tiếng Việt lẫn tiếng Anh)
    - OpenAI text-embedding-3-small (1536 dim, API)

Vector store options:
    - ChromaDB (khuyến cáo: đơn giản, local persistent, không cần Docker)
    - Weaviate (hỗ trợ hybrid search built-in, cần Docker/Cloud)
    - FAISS (chỉ dense search)

Cài đặt:
    pip install langchain-text-splitters sentence-transformers chromadb

Lưu ý quan trọng: nếu sau này đổi corpus (đổi chủ đề, thêm/bớt tài liệu), phải XÓA
chroma_db/ cũ trước khi reindex (dùng cờ --reset) — nếu không, chunk cũ và mới sẽ
tồn tại lẫn lộn trong cùng collection, retrieval sẽ trả về kết quả rác từ dữ liệu cũ.

Chạy:
    python src/task4_chunking_indexing.py            # upsert (idempotent, giữ dữ liệu cũ)
    python src/task4_chunking_indexing.py --reset     # xóa sạch collection trước khi index lại
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).parent.parent
STANDARDIZED_DIR = PROJECT_ROOT / "data" / "standardized"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
LOG_DIR = PROJECT_ROOT / "logs"


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn của bạn trong comment
# =============================================================================

# CHUNK_SIZE=800: nhét cả file 50 trang vào LLM vừa tốn token vừa làm loãng ngữ
# cảnh; 800 ký tự ≈ 1 đoạn ngữ nghĩa trọn vẹn (1 điều khoản/1 mục chính sách),
# đủ ngắn để retrieval chính xác mà vẫn giữ đủ ngữ cảnh để LLM trả lời đúng.
CHUNK_SIZE = 800
# CHUNK_OVERLAP=100: tránh câu/quy định quan trọng bị cắt đôi ngay ranh giới
# 2 chunk (vd điều kiện học bổng nằm vắt qua 2 chunk sẽ mất một nửa nếu overlap=0).
CHUNK_OVERLAP = 100
CHUNKING_METHOD = "recursive"  # "recursive" | "markdown_header" | "semantic"

# bge-m3: multilingual, xử lý tốt cả tiếng Việt lẫn tiếng Anh — corpus của ta
# song ngữ (PDF có cả 2 thứ tiếng, news tiếng Anh) nên cần 1 embedding space
# chung thay vì 2 model riêng cho từng ngôn ngữ.
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024

# ChromaDB: local persistent, không cần Docker, truy vấn cosine trong vài
# mili-giây thay vì quét tuần tự từng file text — phù hợp quy mô lab (vài
# trăm chunk), không cần hạ tầng server như Weaviate.
VECTOR_STORE = "chromadb"  # "chromadb" | "weaviate" | "faiss"
COLLECTION_NAME = "university_services_docs"

MIN_CHUNK_CHARS = 50  # bỏ chunk rác từ heading lẻ / dòng phân cách
EMBED_BATCH_SIZE = 16
INDEX_BATCH_SIZE = 100
ROLE_SKEW_WARNING_PCT = 90

FRONT_MATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)

# Bảng ánh xạ vai trò (corpus là tài liệu đại học, không phải sàn TMĐT):
#   buyer  → người SỬ DỤNG dịch vụ: sinh viên, ứng viên, phụ huynh
#            (đóng học phí, nộp đơn học bổng, đăng ký KTX, mượn sách).
#   seller → bên CUNG CẤP dịch vụ: nhà trường, phòng ban, giảng viên
#            (quy trình xét duyệt nội bộ, trách nhiệm của trường, chính sách hoàn phí).
#   both   → áp dụng cho cả hai, hoặc không xác định được (mặc định an toàn).
BUYER_KEYWORDS = {
    "sinh viên", "học phí phải nộp", "hạn nộp", "đăng ký", "ứng viên",
    "student", "applicant", "you must pay", "deadline", "eligibility",
}
SELLER_KEYWORDS = {
    "nhà trường", "phòng đào tạo", "hội đồng", "trách nhiệm của trường", "xét duyệt",
    "reserves the right", "committee", "approval process", "refund",
}
# Lưu ý: bản đầu dùng "the university reserves", "the college shall", "refund policy"
# (cụm cứng theo gợi ý của đề bài) nhưng grep trực tiếp trên corpus cho thấy RMIT dùng
# cách diễn đạt khác ("reserves the right", "Committee", "refund" đứng một mình...) nên
# 3 cụm gốc không khớp lần nào → 0% chunk "seller". Đã thay bằng cụm/từ khớp thực tế.


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/chunking_indexing.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task4_chunking_indexing")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "chunking_indexing.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


logger = _setup_logger()

_embedding_model: SentenceTransformer | None = None


def _get_embedding_model() -> SentenceTransformer:
    """Singleton loader — chỉ load bge-m3 (~2.2GB weights) một lần cho cả embed_chunks() và validate_index()."""
    global _embedding_model
    if _embedding_model is None:
        logger.info("⏳ Đang tải embedding model bge-m3 (~2.2GB nếu chưa cache, có thể mất vài phút)...")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def get_embedding_model() -> SentenceTransformer:
    """Alias public của _get_embedding_model() — để Task 5 (và các Task sau dùng
    lại vector store này) import chung 1 singleton thay vì tự load lại model
    (~2.2GB, vài giây) mỗi lần gọi."""
    return _get_embedding_model()


_chroma_client: chromadb.ClientAPI | None = None
_chroma_client_lock = threading.Lock()


def _get_chroma_client() -> chromadb.ClientAPI:
    """Singleton PersistentClient dùng chung cho toàn process.

    PHÁT HIỆN THỰC TẾ (không phải suy đoán): tạo nhiều PersistentClient trỏ
    cùng CHROMA_DIR đồng thời từ nhiều thread (vd Task 9 chạy semantic_search
    và lexical_search song song bằng ThreadPoolExecutor) làm hỏng state nội bộ
    của chromadb — lỗi ngẫu nhiên "'RustBindingsAPI' object has no attribute
    'bindings'" hoặc KeyError ở lần gọi ĐẦU TIÊN trong process. threading.Lock()
    (double-checked locking) đảm bảo chỉ 1 thread khởi tạo client, các thread
    khác chờ rồi dùng lại đúng 1 instance đã tạo.
    """
    global _chroma_client
    if _chroma_client is None:
        with _chroma_client_lock:
            if _chroma_client is None:
                _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _chroma_client


def get_collection() -> chromadb.Collection:
    """Mở collection đã index ở Task 4, CHỈ ĐỌC — không tạo mới.

    Dùng client.get_collection() thay vì get_or_create_collection(): nếu Task 4
    chưa chạy, phải báo lỗi rõ ràng ngay tại đây thay vì âm thầm tạo ra 1
    collection rỗng khiến nơi gọi (vd Task 5 semantic_search) nhận về 0 kết quả
    và tưởng nhầm là do query dở chứ không phải do chưa index.
    """
    client = _get_chroma_client()
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' không tồn tại trong {CHROMA_DIR}. "
            "Chưa chạy Task 4, hãy chạy `python src/task4_chunking_indexing.py` trước."
        ) from exc


def sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """ChromaDB chỉ nhận metadata kiểu scalar (str/int/float/bool) — thay None
    bằng chuỗi rỗng và ép mọi giá trị khác về str, tránh ValueError khi upsert."""
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            sanitized[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        else:
            sanitized[key] = str(value)
    return sanitized


def _parse_front_matter(content: str) -> tuple[dict[str, str], str]:
    """Tách YAML front matter (định dạng key: "value" do Task 3 sinh ra) khỏi body.

    Tự tách bằng regex thay vì python-frontmatter/pyyaml để không thêm dependency
    ngoài requirements.txt — front matter của Task 3 luôn ở dạng chuỗi có quote nên
    parser đơn giản này đủ dùng.
    """
    match = FRONT_MATTER_RE.match(content)
    if not match:
        return {}, content

    fm_block, body = match.group(1), match.group(2)
    metadata: dict[str, str] = {}
    for line in fm_block.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        metadata[key] = value

    return metadata, body.lstrip("\n")


def load_documents() -> list[dict[str, Any]]:
    """
    Đọc toàn bộ markdown files từ data/standardized/ (bỏ qua _manifest.csv —
    glob "*.md" đã tự loại trừ file .csv).

    Parse YAML front matter tách khỏi body: chỉ đưa body đi embed, nếu embed
    cả front matter thì chunk đầu mỗi file sẽ bị nhiễu bởi URL/timestamp.

    Returns:
        List of {'content': str, 'metadata': {doc_id, source, title,
        source_url, category, publisher, language}}
    """
    documents: list[dict[str, Any]] = []
    for md_path in sorted(STANDARDIZED_DIR.rglob("*.md")):
        try:
            raw = md_path.read_text(encoding="utf-8")
            front_matter, body = _parse_front_matter(raw)
            # category lấy từ front matter, fallback theo thư mục cha thực sự
            # (không dùng "legal" in str(path) — dễ khớp nhầm nếu tên file chứa "legal")
            category = front_matter.get("category") or md_path.parent.name
            documents.append({
                "content": body,
                "metadata": {
                    "doc_id": front_matter.get("doc_id", md_path.stem),
                    "source": md_path.name,
                    "title": front_matter.get("title", md_path.stem),
                    "source_url": front_matter.get("source_url", ""),
                    "category": category,
                    "publisher": front_matter.get("publisher", ""),
                    "language": front_matter.get("language", "en"),
                },
            })
        except Exception as exc:  # noqa: BLE001 - 1 file lỗi không được làm dừng cả batch
            logger.error(f"✗ Lỗi đọc {md_path.name}: {exc}")

    return documents


def classify_customer_role(text: str, metadata: dict[str, Any]) -> tuple[str, str]:
    """Gán nhãn customer_role cho 1 chunk (rule-based, đếm từ khóa song ngữ).

    Xem bảng ánh xạ buyer/seller/both ở đầu file. Quy tắc:
        - chỉ buyer_hits > 0            → "buyer"
        - chỉ seller_hits > 0           → "seller"
        - cả hai > 0 hoặc cả hai = 0    → "both"
    role_confidence = "high" khi một bên trội >= 2 lần so với bên kia (và role
    không phải "both"), ngược lại "low" — để biết chunk nào cần review thủ công.

    `metadata` (category, source, ...) hiện chưa dùng trong rule nhưng được giữ
    trong signature để có thể mở rộng rule theo category (vd ưu tiên "seller"
    cho category=legal) mà không phải đổi chữ ký hàm ở call site.

    Trả về (customer_role, role_confidence) thay vì chỉ customer_role để tránh
    quét lại 2 tập từ khóa 2 lần cho cùng 1 đoạn text.
    """
    lowered = text.lower()
    buyer_hits = sum(1 for kw in BUYER_KEYWORDS if kw in lowered)
    seller_hits = sum(1 for kw in SELLER_KEYWORDS if kw in lowered)

    if buyer_hits > 0 and seller_hits == 0:
        role = "buyer"
    elif seller_hits > 0 and buyer_hits == 0:
        role = "seller"
    else:
        role = "both"

    confidence = "high" if role != "both" and abs(buyer_hits - seller_hits) >= 2 else "low"
    return role, confidence


def chunk_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Chunk documents bằng RecursiveCharacterTextSplitter, ưu tiên cắt tại heading
    Markdown trước để giữ trọn ý, gắn customer_role + role_confidence cho từng
    chunk (không phải từng file — 1 file học phí có thể vừa nói nghĩa vụ sinh
    viên vừa nói quy trình phòng tài chính).

    Returns:
        List of {'content': str, 'metadata': dict} — mỗi item là 1 chunk
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    for doc in documents:
        try:
            splits = splitter.split_text(doc["content"])
        except Exception as exc:  # noqa: BLE001 - 1 file lỗi không được làm dừng cả batch
            logger.error(f"✗ Lỗi chunk {doc['metadata']['source']}: {exc}")
            continue

        n_total = len(splits)
        for i, chunk_text in enumerate(splits):
            char_count = len(chunk_text)
            if char_count < MIN_CHUNK_CHARS:
                continue

            role, confidence = classify_customer_role(chunk_text, doc["metadata"])
            metadata = sanitize_metadata({
                **doc["metadata"],
                "chunk_index": i,
                "chunk_total": n_total,
                "customer_role": role,
                "role_confidence": confidence,
                "char_count": char_count,
            })
            chunks.append({"content": chunk_text, "metadata": metadata})

    return chunks


def embed_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Embed toàn bộ chunks bằng bge-m3, normalize bắt buộc vì collection dùng
    cosine distance.

    Returns:
        Mỗi chunk dict được thêm key 'embedding': list[float]
    """
    if not chunks:
        return chunks

    model = _get_embedding_model()
    texts = [c["content"] for c in chunks]
    embeddings = model.encode(
        texts, batch_size=EMBED_BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True
    )

    assert len(embeddings[0]) == EMBEDDING_DIM, (
        f"Embedding dim {len(embeddings[0])} != EMBEDDING_DIM={EMBEDDING_DIM} "
        "— có thể đã load nhầm model."
    )

    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb.tolist()

    return chunks


def index_to_vectorstore(chunks: list[dict[str, Any]], reset: bool = False) -> None:
    """
    Lưu chunks vào ChromaDB theo batch INDEX_BATCH_SIZE chunk/lần, dùng upsert()
    (không phải add()) để chạy lại không lỗi duplicate ID.

    id = f"{doc_id}::{category}::{chunk_index:04d}" — unique toàn corpus; công
    thức "{source}_chunk_{index}" (gợi ý cũ) sẽ đụng nhau nếu 2 thư mục
    (legal/news) có file trùng tên.

    reset=True: xóa sạch collection trước khi index lại toàn bộ — bắt buộc khi
    đổi corpus (thêm/bớt tài liệu), nếu không chunk cũ và mới sẽ lẫn lộn, retrieval
    trả về kết quả rác từ dữ liệu cũ.
    """
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = _get_chroma_client()

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            logger.warning(f"⚠ --reset: đã xóa collection cũ '{COLLECTION_NAME}'")
        except Exception:
            pass
    else:
        logger.warning(
            "⚠ Chạy không có --reset: nếu corpus đã đổi (thêm/bớt tài liệu) so với "
            "lần index trước, chunk cũ và mới sẽ lẫn lộn trong collection, retrieval "
            "có thể trả về kết quả rác từ dữ liệu cũ."
        )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    for start in range(0, len(chunks), INDEX_BATCH_SIZE):
        batch = chunks[start:start + INDEX_BATCH_SIZE]
        ids = [
            f"{c['metadata']['doc_id']}::{c['metadata']['category']}::{c['metadata']['chunk_index']:04d}"
            for c in batch
        ]
        try:
            collection.upsert(
                ids=ids,
                documents=[c["content"] for c in batch],
                embeddings=[c["embedding"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
            )
            logger.info(f"  ✓ Indexed batch {start}-{start + len(batch) - 1} ({len(batch)} chunks)")
        except Exception as exc:  # noqa: BLE001 - 1 batch lỗi không được làm dừng cả pipeline
            logger.error(f"✗ Lỗi index batch bắt đầu tại {start}: {exc}")


def _write_chunks_report(chunks: list[dict[str, Any]]) -> None:
    """Xuất data/standardized/_chunks_report.csv (file mới, không sửa file gốc nào)."""
    report_path = STANDARDIZED_DIR / "_chunks_report.csv"
    columns = ["chunk_id", "doc_id", "source", "category", "customer_role", "role_confidence", "char_count"]
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for c in chunks:
            m = c["metadata"]
            chunk_id = f"{m['doc_id']}::{m['category']}::{m['chunk_index']:04d}"
            writer.writerow({
                "chunk_id": chunk_id, "doc_id": m["doc_id"], "source": m["source"],
                "category": m["category"], "customer_role": m["customer_role"],
                "role_confidence": m["role_confidence"], "char_count": m["char_count"],
            })
    logger.info(f"✓ Đã ghi {report_path} ({len(chunks)} dòng)")


def validate_index(chunks: list[dict[str, Any]]) -> None:
    """Kiểm tra sau khi index: đối chiếu count, phân bố customer_role, 3 truy vấn thử,
    và xuất _chunks_report.csv."""
    client = _get_chroma_client()
    collection = client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    db_count = collection.count()

    print(f"\nCollection count trong DB: {db_count} | Số chunk tạo ra ở lần chạy này: {len(chunks)}")
    if db_count != len(chunks):
        print("⚠ Số lượng khác nhau — DB có thể đang tích lũy dữ liệu từ các lần chạy trước (chưa dùng --reset).")

    role_counts = Counter(c["metadata"]["customer_role"] for c in chunks)
    total = len(chunks) or 1
    print("\nPhân bố customer_role:")
    for role in ("buyer", "seller", "both"):
        cnt = role_counts.get(role, 0)
        pct = cnt / total * 100
        flag = "  ⚠ quá thiên lệch (rule-based cần xem lại)" if pct > ROLE_SKEW_WARNING_PCT else ""
        print(f"  {role:<8}: {cnt:>4} chunk ({pct:5.1f}%){flag}")

    test_queries: list[tuple[str, dict[str, str] | None]] = [
        ("Học phí học kỳ và hạn nộp", {"customer_role": "buyer"}),
        ("Điều kiện xét học bổng", None),
        ("Quy trình xét duyệt của nhà trường", {"customer_role": "seller"}),
    ]

    model = _get_embedding_model()
    print("\nTruy vấn thử:")
    for query, where in test_queries:
        query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()
        kwargs: dict[str, Any] = {"query_embeddings": [query_embedding], "n_results": 3}
        if where:
            kwargs["where"] = where

        try:
            result = collection.query(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 1 query lỗi không được làm dừng phần validate còn lại
            print(f"\n  Query: \"{query}\" (where={where}) → ✗ lỗi: {exc}")
            continue

        where_label = f" (where={where})" if where else ""
        print(f"\n  Query: \"{query}\"{where_label}")
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        if not docs:
            print("    (không có kết quả)")
        for doc, meta, dist in zip(docs, metas, dists):
            preview = doc[:120].replace("\n", " ")
            print(f"    - [{meta.get('source')}] role={meta.get('customer_role')} dist={dist:.4f} | {preview}")

    _write_chunks_report(chunks)


def run_pipeline() -> None:
    """Chạy toàn bộ pipeline: load → chunk → embed → index → validate."""
    parser = argparse.ArgumentParser(description="Task 4 - Chunking & Indexing")
    parser.add_argument(
        "--reset", action="store_true",
        help="Xóa collection cũ trước khi index lại toàn bộ corpus (bắt buộc khi đổi corpus)",
    )
    args, _ = parser.parse_known_args()

    print("=" * 50)
    print("Task 4: Chunking & Indexing")
    print(f"  Chunking: {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"  Embedding: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")
    print(f"  Vector Store: {VECTOR_STORE}")
    print("=" * 50)

    docs = load_documents()
    logger.info(f"✓ Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    logger.info(f"✓ Created {len(chunks)} chunks")

    chunks = embed_chunks(chunks)
    logger.info(f"✓ Embedded {len(chunks)} chunks")

    index_to_vectorstore(chunks, reset=args.reset)
    logger.info(f"✓ Indexed to vector store (collection={COLLECTION_NAME})")

    validate_index(chunks)


if __name__ == "__main__":
    run_pipeline()
