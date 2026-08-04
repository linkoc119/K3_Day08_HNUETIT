"""
Task 9 — Retrieval Pipeline Hoàn Chỉnh.

Kết hợp semantic search + lexical search + reranking + PageIndex fallback
thành một pipeline thống nhất.

Logic:
    1. Chạy semantic_search + lexical_search song song
    2. Merge kết quả (RRF hoặc weighted fusion)
    3. Rerank
    4. Nếu top result score < threshold → fallback sang PageIndex
    5. Return top_k results

⚠️ BẪY THƯỜNG GẶP — đọc kỹ trước khi code:
    Nếu bạn dùng điểm RRF đã fuse (Task 7) để so với score_threshold, bạn sẽ gặp bug
    thật: RRF max score luôn ≈ 1/(k+1) ≈ 0.0164 (k=60) BẤT KỂ nội dung có liên quan
    hay không. Nếu đặt threshold thấp (như 0.005) để "hợp" với thang điểm RRF, thực
    chất KHÔNG câu hỏi nào đủ thấp để trigger fallback nữa — kể cả query hoàn toàn vô
    nghĩa vẫn trả về kết quả "hybrid" (rác) thay vì fallback đúng như thiết kế.

    Cách sửa đúng: giữ điểm cosine similarity GỐC của semantic_search (trước khi qua
    RRF) làm căn cứ quyết định fallback, tách biệt khỏi điểm RRF dùng để sắp xếp kết
    quả cuối cùng. Calibrate threshold bằng cách tự đo: chạy vài câu hỏi chắc chắn
    liên quan và vài câu chắc chắn lạc đề/rác qua semantic_search, xem khoảng cách
    điểm số giữa hai nhóm rồi chọn ngưỡng nằm giữa (calibrate_threshold()).

Chạy:
    python src/task9_retrieval_pipeline.py               # 4 query mẫu + ablation
    python src/task9_retrieval_pipeline.py --calibrate    # đo lại threshold, ghi
                                                            # data/threshold_calibration.json

    src/ đã có __init__.py (dùng chung bởi Task 5-8 và bộ test chấm điểm qua
    `from src.taskN_... import ...`), nên module này dùng cùng pattern import
    try/except (thử `from src.taskN...` trước, fallback `from taskN...`) để chạy
    được CẢ hai cách: trực tiếp `python src/task9_retrieval_pipeline.py` (src/
    nằm trong sys.path[0]) LẪN import qua package `from src.task9_retrieval_pipeline
    import retrieve` (dùng bởi Task 10 và bộ test) — không cần `python -m`.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from src.task5_semantic_search import semantic_search
    from src.task6_lexical_search import lexical_search
    from src.task7_reranking import RRF_K_DEFAULT, rerank, rerank_rrf
    from src.task8_pageindex_vectorless import pageindex_search
except ImportError:
    from task5_semantic_search import semantic_search  # type: ignore[no-redef]
    from task6_lexical_search import lexical_search  # type: ignore[no-redef]
    from task7_reranking import RRF_K_DEFAULT, rerank, rerank_rrf  # type: ignore[no-redef]
    from task8_pageindex_vectorless import pageindex_search  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
CALIBRATION_PATH = PROJECT_ROOT / "data" / "threshold_calibration.json"


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/retrieval_pipeline.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task9_retrieval_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "retrieval_pipeline.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


logger = _setup_logger()


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================
# CONFIGURATION
# =============================================================================

# SCORE_THRESHOLD=0.5285 — ĐO THẬT bằng calibrate_threshold() ngày 2026-08-04
# trên corpus RMIT (504 chunk, bge-m3), margin=0.5:
#   relevant   (5 câu, vd "học phí một học kỳ"):  min=0.5645 max=0.7103 mean=0.6385
#   irrelevant (5 câu, vd "công thức nấu phở"):   min=0.3773 max=0.4641 mean=0.4185
#   threshold = mean_irrelevant + 0.5*(mean_relevant - mean_irrelevant) = 0.5285
#   KHÔNG chồng lấn: min_relevant (0.5645) > max_irrelevant (0.4641) — có khoảng
#   trống [0.4641, 0.5645] để đặt threshold, ngưỡng tách sạch 2 nhóm tồn tại thật.
# Xem số liệu đầy đủ trong data/threshold_calibration.json (file này bị
# calibrate_threshold() ghi đè mỗi lần chạy lại — giá trị dưới đây là snapshot
# tại thời điểm đo, chạy `--calibrate` để cập nhật khi corpus đổi).
SCORE_THRESHOLD = 0.5285
DEFAULT_TOP_K = 5
RERANK_METHOD = "rrf"  # "cross_encoder" | "mmr" | "rrf"

RELEVANT_QUERIES = [
    "học phí một học kỳ",
    "điều kiện xét học bổng",
    "đặt phòng học thư viện",
    "đăng ký ký túc xá",
    "tuition payment deadline",
]
IRRELEVANT_QUERIES = [
    "công thức nấu phở",
    "xyzabc123nonsense",
    "giá bitcoin hôm nay",
    "cách sửa xe máy",
    "lịch thi đấu Ngoại hạng Anh",
]


def calibrate_threshold(
    relevant_queries: list[str] | None = None,
    irrelevant_queries: list[str] | None = None,
    margin: float = 0.5,
) -> dict[str, Any]:
    """
    Đo THẬT điểm cosine top-1 của semantic_search() cho 2 nhóm query (liên
    quan / lạc đề) trên chính corpus đang dùng, rồi đề xuất SCORE_THRESHOLD dựa
    trên số liệu đo được — KHÔNG copy nguyên 1 con số mẫu, vì mỗi corpus/
    embedding model cho khoảng điểm khác nhau.

    threshold = mean_irrelevant + margin * (mean_relevant - mean_irrelevant)

    In bảng đối chiếu 2 nhóm và CẢNH BÁO nếu chồng lấn (min_relevant <=
    max_irrelevant): khi đó không tồn tại ngưỡng tách sạch 2 nhóm bằng 1 giá
    trị threshold đơn — phải ghi nhận hạn chế này trong báo cáo thay vì chọn
    đại một con số "đẹp" mà không có cơ sở.

    Ghi kết quả ra data/threshold_calibration.json.
    """
    relevant_queries = relevant_queries or RELEVANT_QUERIES
    irrelevant_queries = irrelevant_queries or IRRELEVANT_QUERIES

    def _top1_scores(queries: list[str]) -> list[float]:
        scores = []
        for q in queries:
            try:
                r = semantic_search(q, top_k=1)
                scores.append(r[0]["score"] if r else 0.0)
            except Exception as exc:  # noqa: BLE001 - 1 query lỗi không được dừng cả calibration
                logger.error(f"✗ Lỗi semantic_search khi calibrate cho '{q}': {exc}")
                scores.append(0.0)
        return scores

    relevant_scores = _top1_scores(relevant_queries)
    irrelevant_scores = _top1_scores(irrelevant_queries)

    def _stats(scores: list[float]) -> dict[str, float]:
        return {"min": min(scores), "max": max(scores), "mean": sum(scores) / len(scores)}

    rel_stats = _stats(relevant_scores)
    irr_stats = _stats(irrelevant_scores)
    threshold = irr_stats["mean"] + margin * (rel_stats["mean"] - irr_stats["mean"])
    overlap = rel_stats["min"] <= irr_stats["max"]

    print(f"\n{'Nhóm':<12} {'Query':<38} {'Score':>8}")
    print("-" * 60)
    for q, s in zip(relevant_queries, relevant_scores):
        print(f"{'relevant':<12} {q:<38} {s:>8.4f}")
    for q, s in zip(irrelevant_queries, irrelevant_scores):
        print(f"{'irrelevant':<12} {q:<38} {s:>8.4f}")
    print("-" * 60)
    print(f"relevant:   min={rel_stats['min']:.4f}  max={rel_stats['max']:.4f}  mean={rel_stats['mean']:.4f}")
    print(f"irrelevant: min={irr_stats['min']:.4f}  max={irr_stats['max']:.4f}  mean={irr_stats['mean']:.4f}")
    print(f"→ threshold đề xuất = {threshold:.4f}  (margin={margin})")
    if overlap:
        print(
            f"⚠ CHỒNG LẤN: min_relevant ({rel_stats['min']:.4f}) <= max_irrelevant ({irr_stats['max']:.4f}) "
            "— không tồn tại ngưỡng tách sạch 2 nhóm bằng 1 giá trị threshold đơn."
        )
    else:
        print(f"✓ Không chồng lấn — có khoảng trống [{irr_stats['max']:.4f}, {rel_stats['min']:.4f}] để đặt threshold.")

    result = {
        "measured_at": _now_iso(),
        "relevant_queries": relevant_queries,
        "relevant_scores": relevant_scores,
        "relevant_stats": rel_stats,
        "irrelevant_queries": irrelevant_queries,
        "irrelevant_scores": irrelevant_scores,
        "irrelevant_stats": irr_stats,
        "margin": margin,
        "suggested_threshold": round(threshold, 4),
        "overlap": overlap,
    }

    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"✓ Đã ghi {CALIBRATION_PATH}, threshold đề xuất = {threshold:.4f}")

    return result


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
    customer_role: str | None = None,
    category: str | None = None,
    enable_fallback: bool = True,
    gating_source: str = "cosine",
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """
    Retrieval pipeline hoàn chỉnh với fallback logic.

    Pipeline:
        Query
          ├→ Semantic Search → dense_results (giữ điểm cosine gốc)
          ├→ Lexical Search  → sparse_results
          │     (2 nhánh chạy // bằng ThreadPoolExecutor(max_workers=2))
          │
          ├→ gating_score = dense_results[0]["score"] NGAY SAU Step 1 — TRƯỚC
          │     mọi merge/rerank. Đây là dòng quan trọng nhất của pipeline:
          │     tách bạch điểm-để-QUYẾT-ĐỊNH (gating_score, cosine gốc [0,1])
          │     khỏi điểm-để-XẾP-HẠNG (score cuối, RRF/rerank — xem cảnh báo
          │     đầu file). Không bao giờ để 1 biến đảm nhiệm cả 2 vai trò.
          │
          ├→ Merge (RRF, k=60) → merged (source="hybrid")
          ├→ Rerank (RERANK_METHOD, bỏ qua nếu ="rrf" vì merge đã LÀ RRF rồi —
          │     gọi lại rerank(method="rrf") trên 1 list duy nhất là no-op có
          │     cảnh báo, xem docstring rerank() ở Task 7) → final_results
          │
          └→ Nếu enable_fallback và gating_score < score_threshold:
                └→ PageIndex Vectorless → fallback (source="pageindex")
                   fallback rỗng → vẫn trả final_results (hybrid), không mất
                   trắng kết quả chỉ vì fallback không tìm thấy gì thêm.

    Args:
        query: câu truy vấn.
        top_k: số kết quả cuối cùng, phải > 0.
        score_threshold: ngưỡng gating_score (cosine gốc), KHÔNG phải RRF score.
        use_reranking: có áp dụng Step rerank hay không.
        customer_role: truyền xuống Task 5 & 6 ("buyer"|"seller"|"both"|None).
        category: truyền xuống Task 5 & 6 ("legal"|"news"|None).
        enable_fallback: tắt khi chưa chạy Task 8 hoặc hết quota PageIndex.
        gating_source: "cosine" (mặc định, khớp calibrate_threshold()) hoặc
            "cross_encoder" — nếu RERANK_METHOD="cross_encoder", điểm
            cross-encoder của top-1 CŨNG là điểm liên quan thật (không phải
            rank-based), có thể gate tốt hơn cosine thuần.
        verbose: in chi tiết quyết định fallback ra stdout.

    Returns:
        List[{'rank', 'content', 'score', 'score_type', 'gating_score',
        'fallback_triggered', 'source', 'metadata'}]. Trả [] nếu query rỗng
        hoặc pipeline lỗi toàn bộ — đây là entry point cho Task 10, PHẢI fail-soft.
    """
    if not query or not query.strip():
        return []
    if top_k <= 0:
        raise ValueError(f"top_k phải > 0, hiện là {top_k}")

    timings: dict[str, float] = {}
    t_pipeline = time.perf_counter()
    degraded_mode = False

    try:
        # --- Step 1: 2 nhánh retrieval song song ---
        t0 = time.perf_counter()
        dense_results: list[dict[str, Any]] = []
        sparse_results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_dense = executor.submit(
                semantic_search, query, top_k=top_k * 4, customer_role=customer_role, category=category
            )
            future_sparse = executor.submit(
                lexical_search, query, top_k=top_k * 4, customer_role=customer_role, category=category
            )
            try:
                dense_results = future_dense.result()
            except Exception as exc:  # noqa: BLE001 - 1 nhánh chết vẫn chạy tiếp nhánh còn lại
                logger.error(f"✗ semantic_search lỗi: {exc}")
                degraded_mode = True
            try:
                sparse_results = future_sparse.result()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"✗ lexical_search lỗi: {exc}")
                degraded_mode = True
        timings["semantic_lexical_parallel_ms"] = (time.perf_counter() - t0) * 1000

        # --- Step 2: CHỐT gating_score NGAY SAU Step 1 (xem cảnh báo docstring) ---
        gating_score = dense_results[0]["score"] if dense_results else 0.0

        # --- Step 3: merge bằng RRF ---
        t0 = time.perf_counter()
        try:
            merged = rerank_rrf([dense_results, sparse_results], top_k=top_k * 2, k=RRF_K_DEFAULT)
            for item in merged:
                item["source"] = "hybrid"
        except Exception as exc:  # noqa: BLE001
            logger.error(f"✗ RRF merge lỗi: {exc}")
            merged = []
            degraded_mode = True
        timings["rrf_merge_ms"] = (time.perf_counter() - t0) * 1000

        # --- Step 4: rerank (bỏ qua nếu method="rrf" — Step 3 đã LÀ RRF) ---
        t0 = time.perf_counter()
        if use_reranking and merged and RERANK_METHOD != "rrf":
            try:
                final_results = rerank(query, merged, top_k=top_k, method=RERANK_METHOD)
                for item in final_results:
                    item["source"] = "hybrid"
            except Exception as exc:  # noqa: BLE001
                logger.error(f"✗ Rerank lỗi (method={RERANK_METHOD}): {exc}")
                final_results = merged[:top_k]
        else:
            final_results = merged[:top_k]
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

        if gating_source == "cross_encoder" and RERANK_METHOD == "cross_encoder" and final_results:
            gating_score = final_results[0].get("rerank_score", gating_score)

        # --- Step 5: quyết định fallback ---
        fallback_triggered = False
        timings["fallback_ms"] = 0.0
        output_items = final_results

        if enable_fallback and gating_score < score_threshold:
            if verbose:
                print(f"  ⚠ gating_score ({gating_score:.4f}) < threshold ({score_threshold}) → thử fallback PageIndex")
            t0 = time.perf_counter()
            fallback: list[dict[str, Any]] = []
            try:
                fallback = pageindex_search(query, top_k=top_k)
            except Exception as exc:  # noqa: BLE001 - Task 8 đã fail-soft nhưng vẫn bọc thêm ở đây
                logger.error(f"✗ pageindex_search lỗi: {exc}")
            timings["fallback_ms"] = (time.perf_counter() - t0) * 1000

            if fallback:
                fallback_triggered = True
                output_items = fallback
            else:
                logger.warning("⚠ gating_score thấp, đã thử fallback nhưng không có kết quả — trả kết quả hybrid gốc.")

        # --- Step 6: chuẩn hóa output ---
        results: list[dict[str, Any]] = []
        for rank, item in enumerate(output_items[:top_k], start=1):
            if fallback_triggered:
                score = item.get("score", 0.0)
                score_type = item.get("score_type", "rank_based_synthetic")
                source = "pageindex"
            else:
                score_type = next((k for k in ("rerank_score", "mmr_score", "rrf_score") if k in item), "score")
                score = item.get(score_type, item.get("score", 0.0))
                source = "hybrid"

            results.append({
                "rank": rank,
                "content": item.get("content", ""),
                "score": round(float(score), 4),
                "score_type": score_type,
                "gating_score": round(float(gating_score), 4),
                "fallback_triggered": fallback_triggered,
                "source": source,
                "metadata": item.get("metadata", {}),
            })

        total_ms = (time.perf_counter() - t_pipeline) * 1000
        timings["total_ms"] = total_ms
        logger.info(
            f'Query: "{query[:60]}" | gating_score={gating_score:.4f} threshold={score_threshold} '
            f"fallback={fallback_triggered} degraded={degraded_mode} results={len(results)} | "
            f"timings={ {k: round(v, 1) for k, v in timings.items()} }"
        )
        if verbose:
            print(f"  Timings (ms): {json.dumps({k: round(v, 1) for k, v in timings.items()}, ensure_ascii=False)}")

        return results

    except Exception as exc:  # noqa: BLE001 - entry point cho Task 10, PHẢI fail-soft tuyệt đối
        logger.error(f"✗ Lỗi không mong đợi trong retrieve(): {exc}")
        return []


def _format_results(results: list[dict[str, Any]]) -> str:
    """In kết quả dạng bảng: rank | score | score_type | gating | source | 80 ký tự đầu content."""
    if not results:
        return "  (không có kết quả)"
    lines = [f"  {'#':>3} {'Score':>7} {'Type':<14} {'Gating':>7} {'Source':<10} Content"]
    lines.append("  " + "-" * 120)
    for r in results:
        preview = r["content"][:75].replace("\n", " ")
        lines.append(
            f"  {r['rank']:>3} {r['score']:>7.4f} {r['score_type']:<14} {r['gating_score']:>7.4f} "
            f"{r['source']:<10} {preview}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Task 9 - Retrieval Pipeline")
    parser.add_argument("--calibrate", action="store_true", help="Đo lại SCORE_THRESHOLD, ghi threshold_calibration.json")
    args = parser.parse_args()

    if args.calibrate:
        calibrate_threshold()
        raise SystemExit(0)

    print("=" * 70)
    print("Task 9: Retrieval Pipeline")
    print(f"  SCORE_THRESHOLD={SCORE_THRESHOLD} | RERANK_METHOD={RERANK_METHOD}")
    print("=" * 70)

    test_queries = [
        "What is the tuition fee at RMIT Vietnam?",
        "How do I book a library study room?",
        "What scholarships are available for international students?",
        "xyzabc123nonsense",  # Query không có kết quả → phải trigger fallback
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        print("-" * 60)
        results = retrieve(q, top_k=3, verbose=True)
        print(_format_results(results))

    # --- Minh chứng cái bẫy: RRF top-1 (~0.0164) vs cosine top-1 (thấp thật) trên query rác ---
    print(f"\n{'=' * 70}\nMinh chứng cái bẫy — query rác \"xyzabc123nonsense\"")
    try:
        dense = semantic_search("xyzabc123nonsense", top_k=5)
        sparse = lexical_search("xyzabc123nonsense", top_k=5)
        rrf_out = rerank_rrf([dense, sparse], top_k=1, k=RRF_K_DEFAULT)
        rrf_top1 = rrf_out[0]["rrf_score"] if rrf_out else 0.0
        cosine_top1 = dense[0]["score"] if dense else 0.0
        print(f"  RRF top-1 score    = {rrf_top1:.4f}  (lý thuyết 1 ranker ≈ 1/{RRF_K_DEFAULT + 1} = {1 / (RRF_K_DEFAULT + 1):.4f})")
        print(f"  Cosine top-1 (gốc) = {cosine_top1:.4f}")
        print(
            "  → RRF score gần như không đổi bất kể query có liên quan hay không (chỉ phụ thuộc thứ hạng), "
            "trong khi cosine gốc phản ánh đúng độ liên quan thấp — đây là lý do gating_score PHẢI lấy từ cosine, không từ RRF."
        )
    except Exception as exc:
        print(f"  ⚠ Lỗi minh chứng: {exc}")

    # --- Ablation: 4 cấu hình trên 3 query liên quan ---
    print(f"\n{'=' * 70}\nAblation — 4 cấu hình trên 3 query liên quan")
    ablation_queries = ["học phí một học kỳ", "điều kiện xét học bổng", "đặt phòng học thư viện"]
    for q in ablation_queries:
        print(f"\nQuery: \"{q}\"")
        try:
            only_semantic = semantic_search(q, top_k=3)
            only_lexical = lexical_search(q, top_k=3)
            hybrid_no_rerank = retrieve(q, top_k=3, use_reranking=False, enable_fallback=False)
            hybrid_rerank = retrieve(q, top_k=3, use_reranking=True, enable_fallback=False)

            print(f"  [only-semantic] top-1: {only_semantic[0]['content'][:70]!r}" if only_semantic else "  [only-semantic] (rỗng)")
            print(f"  [only-lexical]  top-1: {only_lexical[0]['content'][:70]!r}" if only_lexical else "  [only-lexical] (rỗng)")
            print(f"  [hybrid-no-rerank] top-1: {hybrid_no_rerank[0]['content'][:70]!r}" if hybrid_no_rerank else "  [hybrid-no-rerank] (rỗng)")
            print(f"  [hybrid-rerank] top-1: {hybrid_rerank[0]['content'][:70]!r}" if hybrid_rerank else "  [hybrid-rerank] (rỗng)")
        except Exception as exc:
            print(f"  ⚠ Lỗi ablation: {exc}")

    # --- Test filter customer_role ---
    print(f"\n{'=' * 70}\nTest filter — retrieve(\"quy trình xét duyệt\", customer_role=\"seller\")")
    filtered = retrieve("quy trình xét duyệt", top_k=3, customer_role="seller", enable_fallback=False)
    print(_format_results(filtered))
