"""
Task 7 — Reranking Module.

Chấm lại và sắp xếp lại candidate lấy từ Task 5 (semantic_search, dense) và/hoặc
Task 6 (lexical_search, BM25). Kết quả sẽ được Task 9 dùng làm ngữ cảnh cho LLM.

3 phương pháp:
    - RRF (Reciprocal Rank Fusion): hợp nhất nhiều ranked list dựa trên THỨ HẠNG,
      không cần model/API, không bị vênh thang đo giữa cosine [0,1] và BM25 (không
      chặn trên). PHƯƠNG PHÁP MẶC ĐỊNH của module này.
    - MMR (Maximal Marginal Relevance): chọn greedy để cân bằng relevance và
      diversity, tránh trả về nhiều chunk gần giống nhau (do overlap=100 ở Task 4).
    - Cross-encoder: chấm điểm (query, document) cùng lúc qua 1 model — chính xác
      hơn nhưng chậm hơn nhiều, không so sánh được điểm với 2 phương pháp trên.

CẢNH BÁO QUAN TRỌNG về RRF: rrf_score chỉ phụ thuộc THỨ HẠNG, không phản ánh độ
liên quan thực sự của truy vấn với corpus. Với k=60, 1 chunk đứng rank=1 ở 1
ranker bất kỳ luôn đóng góp 1/(60+1) ≈ 0.0164 vào rrf_score CỦA NÓ — kể cả khi
truy vấn hoàn toàn lạc đề (RRF vẫn phải chọn ra "hạng 1" nào đó trong corpus).
=> Task 9 KHÔNG được dùng rrf_score làm ngưỡng fallback/từ chối trả lời — phải
dùng original_score (cosine similarity gốc) hoặc rerank_score (cross-encoder).

Module này CHỈ ĐỌC ChromaDB (không upsert/delete/reset). Mọi lệnh test nằm trong
`if __name__ == "__main__":` để module import được từ file khác mà không tự chạy.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder

try:
    from src.task4_chunking_indexing import get_collection, get_embedding_model
except ImportError:
    from task4_chunking_indexing import get_collection, get_embedding_model  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).parent.parent
LOG_DIR = PROJECT_ROOT / "logs"

# RRF k=60 (Cormack et al. 2009): k lớn làm giảm ảnh hưởng của chênh lệch thứ
# hạng ở top đầu — 1/(60+1) − 1/(60+2) ≈ 0.00026, gần như không phân biệt rank 1
# và rank 2 — tránh để 1 ranker áp đảo kết quả chỉ vì hơn 1 bậc xếp hạng.
RRF_K_DEFAULT = 60

# λ=0.7: ưu tiên độ liên quan (relevance) hơn đa dạng (diversity) theo tỷ lệ
# 70/30 — hợp lý cho RAG vì câu trả lời cần đúng trọng tâm trước, đa dạng nguồn
# chỉ là lợi ích phụ để tránh nhồi nhét nhiều chunk gần giống nhau (do
# CHUNK_OVERLAP=100 ở Task 4 khiến các chunk liền kề có thể trùng nội dung).
MMR_LAMBDA_DEFAULT = 0.7

# Model cross-encoder multilingual chạy local (không cần API key) — corpus của
# ta song ngữ Anh-Việt nên không dùng model chỉ hỗ trợ tiếng Anh (vd
# ms-marco-MiniLM). Chọn bge-reranker-v2-m3 (cùng nhóm BAAI với bge-m3 dùng ở
# Task 4/5) thay vì jina-reranker-v2 do jina-reranker-v2 dùng custom modeling
# code (trust_remote_code) bị lỗi "cannot import create_position_ids_from_input_ids"
# với bản `transformers` hiện cài trong venv — bge-reranker-v2-m3 là model
# XLM-RoBERTa chuẩn, không cần trust_remote_code nên tránh được xung đột này.
CROSS_ENCODER_MODEL = "BAAI/bge-reranker-v2-m3"
CROSS_ENCODER_BATCH_SIZE = 16


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/rerank.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task7_rerank")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "rerank.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


logger = _setup_logger()


def _chunk_id(item: dict[str, Any]) -> str:
    """Khóa định danh 1 candidate — DÙNG LÀM KHÓA GỘP giữa các ranker, KHÔNG dùng
    content (chuỗi 800 ký tự tốn bộ nhớ làm khóa dict; 2 chunk overlap 100 ký tự
    có thể sinh nội dung trùng dù khác chunk; 1 nhánh có thể trả về content bị
    cắt/chuẩn hóa khác nhánh kia).

    Ưu tiên metadata['chunk_id'] nếu có sẵn; nếu không, suy ra từ
    doc_id::category::chunk_index — đúng bằng định dạng id thật đã dùng khi
    upsert vào Chroma ở Task 4 (index_to_vectorstore), nên còn dùng được để tra
    ngược embedding qua collection.get(ids=...) trong ensure_embeddings().
    Nếu cả 2 đều thiếu, fallback md5(content) và log cảnh báo.
    """
    meta = item.get("metadata") or {}
    chunk_id = meta.get("chunk_id")
    if chunk_id:
        return str(chunk_id)

    doc_id = meta.get("doc_id")
    chunk_index = meta.get("chunk_index")
    if doc_id is not None and chunk_index is not None:
        category = meta.get("category", "")
        return f"{doc_id}::{category}::{int(chunk_index):04d}"

    logger.warning(
        "⚠ Candidate thiếu chunk_id/doc_id+chunk_index trong metadata — fallback "
        "sang md5(content) làm khóa gộp (sẽ không tra được embedding qua Chroma id)."
    )
    return hashlib.md5(item.get("content", "").encode("utf-8")).hexdigest()


def _finalize_item(item: dict[str, Any], new_score_key: str, new_score_value: float, rank: int) -> dict[str, Any]:
    """Trả bản sao candidate: giữ 'score' gốc lại dưới tên 'original_score' (Task 9
    cần nó cho ngưỡng fallback — xem cảnh báo RRF ở docstring đầu file), rồi cập
    nhật 'score' thành điểm rerank mới (nhất quán với quy ước Task 5/6: 'score'
    luôn là điểm dùng để sort của bước hiện hành) và thêm tên riêng (rrf_score/
    mmr_score/rerank_score) để truy vết rõ điểm này đến từ phương pháp nào."""
    out = dict(item)
    if "original_score" not in out and "score" in out:
        out["original_score"] = out["score"]
    new_score_value = round(float(new_score_value), 4)
    out["score"] = new_score_value
    out[new_score_key] = new_score_value
    out["rank"] = rank
    return out


def cosine_sim(a: Any, b: Any) -> float:
    """Cosine similarity giữa 2 vector. Vector Task 4/5 đã normalize_embeddings=True
    nên về lý thuyết cosine sim = dot product, nhưng vẫn chia cho norm ở đây để
    hàm đúng cả khi nhận vector chưa chuẩn hóa; chặn chia cho 0 nếu 1 trong 2
    vector toàn số 0."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def ensure_embeddings(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Đảm bảo mỗi candidate có key 'embedding' (cần cho MMR).

    Kết quả từ Task 5 (semantic_search) KHÔNG kèm embedding — chỉ
    include=["documents","metadatas","distances"]; Task 6 (lexical_search)
    cũng không có embedding (BM25 không dùng vector). Ưu tiên tra lại từ
    ChromaDB theo chunk_id (rẻ, không cần chạy model), fallback encode lại
    bằng bge-m3 cho các candidate không tra được (vd chunk_id là md5 fallback).
    """
    missing = [i for i, c in enumerate(candidates) if c.get("embedding") is None]
    if not missing:
        return candidates

    id_by_idx = {i: _chunk_id(candidates[i]) for i in missing}
    emb_by_id: dict[str, Any] = {}
    try:
        collection = get_collection()
        fetched = collection.get(ids=list(id_by_idx.values()), include=["embeddings"])
        emb_by_id = dict(zip(fetched["ids"], fetched["embeddings"]))
    except Exception as exc:  # noqa: BLE001 - tra Chroma lỗi thì fallback encode lại, không crash
        logger.warning(f"⚠ Không tra được embedding từ Chroma theo id: {exc}")

    still_missing = []
    for i, cid in id_by_idx.items():
        emb = emb_by_id.get(cid)
        if emb is not None:
            candidates[i]["embedding"] = list(emb)
        else:
            still_missing.append(i)

    if still_missing:
        model = get_embedding_model()
        texts = [candidates[i]["content"] for i in still_missing]
        encoded = model.encode(texts, normalize_embeddings=True)
        for i, emb in zip(still_missing, encoded):
            candidates[i]["embedding"] = emb.tolist()
        logger.info(f"  Encode lại {len(still_missing)}/{len(candidates)} candidate không tra được embedding qua id.")

    still_none = [c for c in candidates if c.get("embedding") is None]
    if still_none:
        raise RuntimeError(f"Vẫn còn {len(still_none)} candidate thiếu embedding sau khi tra Chroma + encode lại.")

    return candidates


def rerank_rrf(
    ranked_lists: list[list[dict[str, Any]]],
    top_k: int = 5,
    k: int = RRF_K_DEFAULT,
    weights: list[float] | None = None,
    ranker_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Reciprocal Rank Fusion: RRF(d) = Σ_r  w_r / (k + rank_r(d))

    Hợp nhất nhiều ranked list (vd [Task5 semantic, Task6 lexical]) dựa THUẦN
    TRÊN THỨ HẠNG trong từng list, không dùng giá trị score gốc — nên tránh
    được vấn đề vênh thang đo (cosine [0,1] vs BM25 không chặn trên). Xem cảnh
    báo về ý nghĩa của rrf_score ở docstring đầu file.

    Args:
        ranked_lists: list các list kết quả đã sort giảm dần theo relevance
            (list rỗng sẽ bị bỏ qua, không lỗi).
        top_k: số kết quả cuối cùng, phải > 0.
        k: hằng số RRF (mặc định RRF_K_DEFAULT=60).
        weights: trọng số từng ranker, mặc định None = bằng nhau. Độ dài phải
            khớp số ranked_lists còn lại sau khi bỏ list rỗng.
        ranker_names: tên hiển thị từng ranker cho trường source_rankers, mặc
            định "ranker_0", "ranker_1", ...

    Returns:
        List[{..., 'rrf_score', 'rank', 'source_rankers': list[str]}], chunk
        trùng lặp giữa các ranker được gộp thành 1 item duy nhất (cộng dồn điểm).
    """
    ranked_lists = [rl for rl in ranked_lists if rl]
    if not ranked_lists:
        return []
    if top_k <= 0:
        raise ValueError(f"top_k phải > 0, hiện là {top_k}")

    n_rankers = len(ranked_lists)
    if weights is None:
        weights = [1.0] * n_rankers
    elif len(weights) != n_rankers:
        raise ValueError(f"weights phải có độ dài {n_rankers} (số ranked_lists khác rỗng), hiện có {len(weights)}")
    if ranker_names is None:
        ranker_names = [f"ranker_{i}" for i in range(n_rankers)]

    t0 = time.perf_counter()
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    sources: dict[str, list[str]] = {}
    n_in = 0

    for ranker_idx, ranked_list in enumerate(ranked_lists):
        weight = weights[ranker_idx]
        name = ranker_names[ranker_idx]
        n_in += len(ranked_list)
        for position, item in enumerate(ranked_list, start=1):
            key = _chunk_id(item)
            scores[key] = scores.get(key, 0.0) + weight / (k + position)
            sources.setdefault(key, []).append(f"{name}#{position}")
            items.setdefault(key, item)

    top_k_eff = min(top_k, len(scores))
    ranked_keys = sorted(scores, key=lambda kk: scores[kk], reverse=True)[:top_k_eff]

    results = []
    for rank, key in enumerate(ranked_keys, start=1):
        out = _finalize_item(items[key], "rrf_score", scores[key], rank)
        out["source_rankers"] = sources[key]
        results.append(out)

    logger.info(
        f"RRF: {n_in} candidate vào ({n_rankers} ranker, {len(scores)} chunk duy nhất sau gộp) → "
        f"{len(results)} ra | k={k} | {(time.perf_counter() - t0) * 1000:.2f}ms"
    )
    return results


def rerank_mmr(
    query_embedding: Any,
    candidates: list[dict[str, Any]],
    top_k: int = 5,
    lambda_param: float = MMR_LAMBDA_DEFAULT,
) -> list[dict[str, Any]]:
    """
    Maximal Marginal Relevance (greedy):
        MMR(d) = λ·sim(q,d) − (1−λ)·max_{d'∈selected} sim(d,d')

    λ=1.0 → tương đương sort thuần theo sim(q,d) (bỏ qua diversity hoàn toàn).
    λ=0.0 → tối đa hóa diversity, sau lượt chọn đầu tiên bỏ qua relevance.

    Vector hóa bằng numpy (ma trận sim doc-doc tính 1 lần trước vòng lặp) thay
    vì vòng lặp Python lồng nhau — độ phức tạp O(top_k · n) thay vì O(top_k · n · d)
    lặp lại phép dot product bằng Python mỗi bước.

    Args:
        query_embedding: vector embedding của query (đã hoặc chưa normalize).
        candidates: list candidate — sẽ được ensure_embeddings() bổ sung
            'embedding' nếu thiếu (kết quả Task 5/6 không kèm sẵn).
        top_k: số kết quả cuối, phải > 0.
        lambda_param: trọng số relevance vs diversity, mặc định MMR_LAMBDA_DEFAULT.

    Returns:
        List[{..., 'mmr_score', 'rank'}], giữ 'original_score'.
    """
    if not candidates:
        return []
    if top_k <= 0:
        raise ValueError(f"top_k phải > 0, hiện là {top_k}")

    t0 = time.perf_counter()
    candidates = ensure_embeddings(candidates)
    query_vec = np.asarray(query_embedding, dtype=np.float32)
    doc_vecs = np.array([c["embedding"] for c in candidates], dtype=np.float32)

    doc_norms = np.linalg.norm(doc_vecs, axis=1)
    doc_norms = np.where(doc_norms == 0, 1e-12, doc_norms)
    query_norm = np.linalg.norm(query_vec) or 1e-12

    query_sims = (doc_vecs @ query_vec) / (doc_norms * query_norm)
    doc_doc_sim = (doc_vecs @ doc_vecs.T) / np.outer(doc_norms, doc_norms)

    n = len(candidates)
    top_k_eff = min(top_k, n)
    selected: list[int] = []
    selected_scores: list[float] = []
    remaining = list(range(n))

    for _ in range(top_k_eff):
        if not selected:
            mmr_scores = query_sims[remaining]
        else:
            max_sim_selected = doc_doc_sim[np.ix_(remaining, selected)].max(axis=1)
            mmr_scores = lambda_param * query_sims[remaining] - (1 - lambda_param) * max_sim_selected

        best_pos = int(np.argmax(mmr_scores))
        best_idx = remaining.pop(best_pos)
        selected.append(best_idx)
        selected_scores.append(float(mmr_scores[best_pos]))

    results = [
        _finalize_item(candidates[idx], "mmr_score", score, rank)
        for rank, (idx, score) in enumerate(zip(selected, selected_scores), start=1)
    ]

    logger.info(
        f"MMR: {n} candidate vào → {len(results)} ra | λ={lambda_param} | "
        f"{(time.perf_counter() - t0) * 1000:.1f}ms"
    )
    return results


_cross_encoder: CrossEncoder | None = None


def _get_cross_encoder() -> CrossEncoder:
    """Singleton loader cho cross-encoder local — chỉ load 1 lần.

    device="cpu" ép buộc: GPU trong môi trường này rất nhỏ (~3.6GB) và thường
    đã bị model embedding bge-m3 (Task 4/5, dùng cho MMR) chiếm gần hết, nên để
    CrossEncoder tự chọn CUDA sẽ gây CUDAOutOfMemoryError không ổn định (lúc
    chạy được lúc không, tùy model embedding đã load trước đó chưa). Chạy CPU
    chậm hơn nhưng ổn định, chấp nhận được vì cross-encoder chỉ chấm top vài
    chục candidate mỗi lần, không phải encode toàn corpus như embedding.
    """
    global _cross_encoder
    if _cross_encoder is None:
        logger.info(f"⏳ Đang tải cross-encoder local {CROSS_ENCODER_MODEL} (lần đầu có thể mất vài phút)...")
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
    return _cross_encoder


def _cross_encoder_via_api(query: str, texts: list[str]) -> list[float] | None:
    """Fallback qua Jina Reranker API — CHỈ dùng khi có JINA_API_KEY trong biến
    môi trường (không hard-code key vào file). Timeout 30s, retry tối đa 2 lần.
    Trả None nếu không có key hoặc gọi API thất bại (để rerank_cross_encoder()
    tự quyết định raise lỗi với gợi ý dùng RRF)."""
    api_key = os.getenv("JINA_API_KEY")
    if not api_key:
        return None

    import requests

    url = "https://api.jina.ai/v1/rerank"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": "jina-reranker-v2-base-multilingual", "query": query, "documents": texts}

    for attempt in range(1, 3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            scores_by_idx = {r["index"]: r["relevance_score"] for r in data["results"]}
            return [scores_by_idx[i] for i in range(len(texts))]
        except Exception as exc:  # noqa: BLE001 - retry rồi mới bỏ cuộc, không crash
            logger.warning(f"⚠ Lỗi gọi Jina API (lần {attempt}/2): {exc}")
            if attempt < 2:
                time.sleep(2)
    return None


def rerank_cross_encoder(query: str, candidates: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    """
    Chấm lại candidate bằng cross-encoder: đưa CẢ CẶP (query, document) qua
    model CÙNG LÚC (khác dense retrieval embed 2 bên riêng rồi so cosine), bắt
    được tương tác ngữ nghĩa tinh hơn — thường chính xác hơn nhưng chậm hơn
    nhiều lần vì phải chạy model cho từng cặp tại thời điểm query (không
    pre-compute được như embedding).

    rerank_score là thang điểm RIÊNG của model — KHÔNG so sánh trực tiếp được
    với cosine similarity (Task 5) hay BM25 score (Task 6).

    Thứ tự ưu tiên: model local (không cần API key) → Jina API (chỉ khi có
    JINA_API_KEY trong env) → nếu cả 2 đều hỏng, raise RuntimeError kèm gợi ý
    dùng method="rrf" (không cần model/API nào).
    """
    if not candidates:
        return []
    if top_k <= 0:
        raise ValueError(f"top_k phải > 0, hiện là {top_k}")

    texts = [c["content"] for c in candidates]
    scores: list[float] | None = None
    used = ""

    # t0 đặt SAU khi model đã load xong (_get_cross_encoder singleton) — lần
    # gọi đầu tiên có thể mất hàng chục phút để tải weights, tính vào latency
    # suy luận sẽ làm sai lệch hoàn toàn số liệu so sánh với RRF (mili-giây).
    try:
        model = _get_cross_encoder()
        t0 = time.perf_counter()
        raw_scores = model.predict(
            [(query, t) for t in texts], batch_size=CROSS_ENCODER_BATCH_SIZE, show_progress_bar=True
        )
        scores = [float(s) for s in raw_scores]
        used = "local"
    except Exception as exc:  # noqa: BLE001 - thử fallback API trước khi raise
        logger.warning(f"⚠ Cross-encoder local lỗi: {exc}. Thử fallback Jina API...")
        t0 = time.perf_counter()
        api_scores = _cross_encoder_via_api(query, texts)
        if api_scores is not None:
            scores = api_scores
            used = "api"

    if scores is None:
        raise RuntimeError(
            "Không thể chấm bằng cross-encoder (model local lỗi và không có "
            'JINA_API_KEY để fallback API). Hãy thử rerank(..., method="rrf") — không cần model/API.'
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:top_k]
    results = [_finalize_item(candidates[idx], "rerank_score", scores[idx], rank) for rank, idx in enumerate(order, start=1)]

    logger.info(f"Cross-encoder ({used}): {len(candidates)} candidate vào → {len(results)} ra | {elapsed_ms:.1f}ms")
    return results


def rerank(
    query: str,
    candidates: list[dict[str, Any]] | None = None,
    top_k: int = 5,
    method: str = "rrf",
    ranked_lists: list[list[dict[str, Any]]] | None = None,
    query_embedding: Any = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """
    Interface thống nhất cho 3 phương pháp rerank — đây là hàm nên gọi từ Task 9
    thay vì gọi trực tiếp rerank_rrf/rerank_mmr/rerank_cross_encoder.

    method="rrf": dùng `ranked_lists` nếu có; nếu chỉ có `candidates` (1 list
        duy nhất) thì bọc thành [candidates] và CẢNH BÁO — RRF trên đúng 1
        ranker chỉ giữ nguyên thứ tự gốc, không có gì để "hợp nhất".
    method="mmr": nếu `query_embedding=None`, tự động encode `query` bằng
        bge-m3 (cùng model Task 4/5) để interface thực sự "unified" — người
        gọi không bắt buộc phải tự embed query trước.
    method="cross_encoder": gọi thẳng rerank_cross_encoder(query, candidates, top_k).

    Method không hợp lệ → ValueError.
    """
    if method == "rrf":
        if ranked_lists is not None:
            lists = ranked_lists
        elif candidates:
            logger.warning(
                "⚠ rerank(method='rrf') chỉ nhận được 1 list (candidates), không có ranked_lists — "
                "RRF trên 1 ranker chỉ giữ nguyên thứ tự gốc, không đem lại lợi ích hợp nhất."
            )
            lists = [candidates]
        else:
            lists = []
        return rerank_rrf(lists, top_k=top_k, **kwargs)

    if method == "mmr":
        if not candidates:
            return []
        if query_embedding is None:
            model = get_embedding_model()
            query_embedding = model.encode([query], normalize_embeddings=True)[0]
        return rerank_mmr(query_embedding, candidates, top_k=top_k, **kwargs)

    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates or [], top_k=top_k, **kwargs)

    raise ValueError(f"method không hợp lệ: '{method}'. Chọn 'rrf' | 'mmr' | 'cross_encoder'.")


def _smoke_test_dummy() -> None:
    """Smoke test với dữ liệu giả lập — chạy được dù chưa có Task 4-6 (không đụng Chroma)."""
    print("\n--- Smoke test (dummy data, không cần Chroma) ---")

    dummy_a = [
        {"content": "Tuition fee payment deadline", "score": 0.9, "metadata": {"doc_id": "d1", "chunk_index": 0, "category": "legal", "source": "a.md"}},
        {"content": "Scholarship eligibility criteria", "score": 0.7, "metadata": {"doc_id": "d2", "chunk_index": 0, "category": "legal", "source": "b.md"}},
        {"content": "Library opening hours", "score": 0.5, "metadata": {"doc_id": "d3", "chunk_index": 0, "category": "news", "source": "c.md"}},
    ]
    dummy_b = [
        {"content": "Scholarship eligibility criteria", "score": 8.2, "metadata": {"doc_id": "d2", "chunk_index": 0, "category": "legal", "source": "b.md"}},
        {"content": "Tuition fee payment deadline", "score": 6.1, "metadata": {"doc_id": "d1", "chunk_index": 0, "category": "legal", "source": "a.md"}},
        {"content": "Accommodation advice", "score": 3.0, "metadata": {"doc_id": "d4", "chunk_index": 0, "category": "legal", "source": "d.md"}},
    ]

    rrf_out = rerank_rrf([dummy_a, dummy_b], top_k=4, ranker_names=["dense", "bm25"])
    assert len(rrf_out) == 4, "RRF phải gộp d1,d2,d3,d4 (4 chunk duy nhất) — không nhân đôi d1/d2 dù xuất hiện ở cả 2 list"
    d1_item = next(r for r in rrf_out if r["metadata"]["doc_id"] == "d1")
    assert len(d1_item["source_rankers"]) == 2, "d1 xuất hiện ở cả 2 ranker nên source_rankers phải có 2 phần tử"
    print(f"✓ RRF gộp đúng: {len(rrf_out)} chunk duy nhất từ 2 list x 3 item (có trùng lặp)")
    for r in rrf_out:
        print(f"    rank={r['rank']} rrf_score={r['rrf_score']:.4f} source_rankers={r['source_rankers']} | {r['content'][:40]}")

    # MMR: λ=1.0 phải cho đúng thứ tự relevance thuần (sort theo cosine sim với query)
    rng = np.random.default_rng(42)
    dim = 16
    query_vec = rng.normal(size=dim).astype(np.float32)
    mmr_candidates = []
    for i, item in enumerate(dummy_a):
        vec = query_vec * (0.9 - i * 0.2) + rng.normal(size=dim).astype(np.float32) * 0.1
        mmr_candidates.append({**item, "embedding": vec.tolist()})

    pure_relevance = rerank_mmr(query_vec, [dict(c) for c in mmr_candidates], top_k=3, lambda_param=1.0)
    relevance_order = sorted(range(len(mmr_candidates)), key=lambda i: cosine_sim(query_vec, mmr_candidates[i]["embedding"]), reverse=True)
    mmr_order = [mmr_candidates.index(next(c for c in mmr_candidates if c["content"] == r["content"])) for r in pure_relevance]
    assert mmr_order == relevance_order, "λ=1.0 phải cho đúng thứ tự relevance thuần"
    print(f"✓ MMR λ=1.0 khớp đúng thứ tự relevance thuần: {[dummy_a[i]['content'][:20] for i in mmr_order]}")


if __name__ == "__main__":
    print("=" * 70)
    print("Task 7: Reranking")
    print("=" * 70)

    _smoke_test_dummy()

    try:
        try:
            from src.task5_semantic_search import semantic_search
            from src.task6_lexical_search import lexical_search
        except ImportError:
            from task5_semantic_search import semantic_search  # type: ignore[no-redef]
            from task6_lexical_search import lexical_search  # type: ignore[no-redef]
    except Exception as exc:
        print(f"\n⚠ Không import được Task 5/6 (chưa chạy Task 4?): {exc}")
        raise SystemExit(0)

    query = "học phí và phương thức thanh toán"
    print(f"\n{'=' * 70}\nDữ liệu thật — Query: \"{query}\"")

    sem_results = semantic_search(query, top_k=20)
    bm25_results = lexical_search(query, top_k=20)
    print(f"Semantic: {len(sem_results)} candidate | BM25: {len(bm25_results)} candidate")

    rrf_results = rerank(query, ranked_lists=[sem_results, bm25_results], top_k=5, method="rrf")

    pool: dict[str, dict[str, Any]] = {}
    for lst in (sem_results, bm25_results):
        for item in lst:
            pool.setdefault(_chunk_id(item), item)
    pool_list = list(pool.values())

    mmr_results = rerank(query, candidates=[dict(c) for c in pool_list], top_k=5, method="mmr")

    try:
        ce_results = rerank(query, candidates=[dict(c) for c in pool_list], top_k=5, method="cross_encoder")
    except RuntimeError as exc:
        print(f"\n⚠ Cross-encoder không chạy được: {exc}")
        ce_results = []

    def _rank_lookup(results: list[dict[str, Any]]) -> dict[str, int]:
        return {_chunk_id(r): r["rank"] for r in results}

    sem_rank, bm25_rank = _rank_lookup(sem_results), _rank_lookup(bm25_results)
    rrf_rank, mmr_rank, ce_rank = _rank_lookup(rrf_results), _rank_lookup(mmr_results), _rank_lookup(ce_results)

    ordered_keys = [_chunk_id(r) for r in rrf_results]
    for extra in list(mmr_rank) + list(ce_rank):
        if extra not in ordered_keys:
            ordered_keys.append(extra)

    print(f"\n{'Content (80 ký tự)':<82} {'sem':>4} {'bm25':>5} {'rrf':>4} {'mmr':>4} {'ce':>4}")
    print("-" * 110)
    for key in ordered_keys:
        content = pool.get(key, {}).get("content", "")[:80].replace("\n", " ")
        row = lambda d: str(d.get(key, "-"))  # noqa: E731
        print(f"{content:<82} {row(sem_rank):>4} {row(bm25_rank):>5} {row(rrf_rank):>4} {row(mmr_rank):>4} {row(ce_rank):>4}")

    # --- Minh chứng cảnh báo RRF: truy vấn nhiễu vẫn ra rrf_score ~ đáng kể ---
    noise_query = "công thức nấu phở"
    print(f"\n{'=' * 70}\nTruy vấn nhiễu — \"{noise_query}\" (minh chứng cảnh báo RRF)")
    noise_sem = semantic_search(noise_query, top_k=5)
    noise_bm25 = lexical_search(noise_query, top_k=5)
    noise_rrf = rerank(noise_query, ranked_lists=[noise_sem, noise_bm25], top_k=1, method="rrf")
    if noise_rrf:
        top = noise_rrf[0]
        theoretical_single = 1 / (RRF_K_DEFAULT + 1)
        print(f"  RRF top-1 score thực tế  = {top['rrf_score']:.4f}  (source_rankers={top['source_rankers']})")
        print(f"  1/(k+1) lý thuyết (1 ranker, rank=1) = {theoretical_single:.4f}")
        print(f"  original_score (cosine) của item này = {top.get('original_score', 'N/A')}")
        print(
            "  → rrf_score cao dù truy vấn HOÀN TOÀN LẠC ĐỀ, trong khi original_score (cosine) "
            "thấp mới phản ánh đúng độ liên quan — Task 9 PHẢI dùng original_score/rerank_score "
            "để quyết định fallback, KHÔNG dùng rrf_score."
        )

    # --- Minh chứng tác dụng MMR: lambda thấp → đa dạng nguồn hơn ---
    # Dùng pool lớn hơn (top_k=50 mỗi nhánh thay vì 20 như bảng so sánh chính)
    # vì với top_k=20, top-35 candidate của câu hỏi này gần như chỉ đến từ 1
    # file duy nhất (tuition-fees-rmit.md — tài liệu 60 trang, áp đảo các file
    # khác) nên không đủ đa dạng để MMR thể hiện tác dụng dù λ thấp đến đâu.
    print(f"\n{'=' * 70}\nSo sánh λ MMR (query: \"{query}\", pool lớn hơn để có đủ đa dạng nguồn)")
    diverse_sem = semantic_search(query, top_k=50)
    diverse_bm25 = lexical_search(query, top_k=50)
    diverse_pool: dict[str, dict[str, Any]] = {}
    for lst in (diverse_sem, diverse_bm25):
        for item in lst:
            diverse_pool.setdefault(_chunk_id(item), item)
    diverse_pool_list = list(diverse_pool.values())
    print(f"  Pool: {len(diverse_pool_list)} candidate, {len({c['metadata']['source'] for c in diverse_pool_list})} nguồn khác nhau")

    low_lambda = rerank(query, candidates=[dict(c) for c in diverse_pool_list], top_k=5, method="mmr", lambda_param=0.3)
    high_lambda = rerank(query, candidates=[dict(c) for c in diverse_pool_list], top_k=5, method="mmr", lambda_param=0.9)

    def _n_unique_sources(results: list[dict[str, Any]]) -> int:
        return len({r["metadata"].get("source") for r in results})

    print(f"  λ=0.3 (ưu tiên diversity): {_n_unique_sources(low_lambda)} nguồn khác nhau trong top-5")
    print(f"  λ=0.9 (ưu tiên relevance): {_n_unique_sources(high_lambda)} nguồn khác nhau trong top-5")
