"""
RAG Chatbot — University Services (Starter Template)
Streamlit app kết nối RAG Retrieval (Task 9) và Generation (Task 10).

Chạy:
    streamlit run app.py

Chế độ demo (không cần ChromaDB/API key, để test giao diện):
    APP_DEMO_MODE=1 streamlit run app.py
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Thêm project root vào sys.path để import các task từ src/
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="University Services RAG Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# DEMO_MODE=1: trả dữ liệu giả lập, dùng để test giao diện khi chưa có ChromaDB
# đã index (Task 4) hoặc chưa có OPENROUTER_API_KEY — KHÔNG phải hành vi mặc định.
DEMO_MODE = os.getenv("APP_DEMO_MODE", "0") == "1"

# Timeout tổng cho 1 lượt hỏi-đáp (retrieve + generate). Model :free của OpenRouter
# đôi khi mất 10-65s (đã đo thực tế ở Task 10) — 60s là ngưỡng chấp nhận được cho
# demo trước khi báo lỗi thân thiện thay vì để người dùng chờ vô hạn.
PIPELINE_TIMEOUT_SECONDS = 60

# Import các module Task 9/10 MỘT LẦN ở đầu file — ImportError (vd chạy sai thư
# mục, thiếu dependency) phải báo ngay lúc khởi động, không phải lúc người dùng
# đã gõ câu hỏi rồi mới nhận traceback khó hiểu.
IMPORT_ERROR: Exception | None = None
if not DEMO_MODE:
    try:
        from src.task4_chunking_indexing import get_collection
        from src.task9_retrieval_pipeline import retrieve
        from src.task10_generation import LLM_MODEL, generate_with_citation
    except Exception as exc:  # noqa: BLE001 - hiện lỗi thân thiện ngay, không crash cả app
        IMPORT_ERROR = exc
        LLM_MODEL = "n/a"
else:
    LLM_MODEL = "demo-mode"


# =============================================================================
# HEALTH CHECK — chạy 1 lần khi server khởi động, cache lại
# =============================================================================

@st.cache_resource(show_spinner="Đang kiểm tra hệ thống...")
def health_check() -> dict[str, dict[str, Any]]:
    """Kiểm tra các thành phần bắt buộc trước khi cho người dùng gõ câu hỏi:
    ChromaDB đã index (Task 4) và OPENROUTER_API_KEY có trong .env (Task 10).
    Cache bằng st.cache_resource — chỉ chạy 1 lần/server, không lặp lại mỗi rerun."""
    checks: dict[str, dict[str, Any]] = {}

    try:
        collection = get_collection()
        count = collection.count()
        checks["chromadb"] = {
            "ok": count > 0,
            "detail": f"{count} chunk đã index" if count > 0 else "Collection tồn tại nhưng rỗng (0 chunk)",
            "fix": "Chạy `python src/task4_chunking_indexing.py --reset` để index dữ liệu.",
        }
    except Exception as exc:  # noqa: BLE001
        checks["chromadb"] = {
            "ok": False,
            "detail": str(exc),
            "fix": "Chưa chạy Task 4 — chạy `python src/task4_chunking_indexing.py` trước.",
        }

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    checks["openrouter_key"] = {
        "ok": bool(api_key),
        "detail": f"Đã cấu hình ({len(api_key)} ký tự)" if api_key else "Chưa có trong .env",
        "fix": "Đăng ký key miễn phí tại openrouter.ai/keys rồi thêm OPENROUTER_API_KEY vào file .env ở thư mục gốc project.",
    }
    return checks


# =============================================================================
# HELPERS — dữ liệu demo, cache truy vấn, export hội thoại
# =============================================================================

def _demo_response(query: str) -> dict[str, Any]:
    """Dữ liệu giả lập để test giao diện khi DEMO_MODE=1 (chưa có ChromaDB/API key).

    Rẽ nhánh theo từ khóa trong câu hỏi để minh họa được cả 3 trạng thái UI
    (bình thường / PageIndex fallback / từ chối) mà không cần backend thật —
    hữu ích để chụp ảnh minh họa case fallback khi tài khoản PageIndex thật đã
    hết credit lúc test (xác nhận qua lỗi 403 thật ở Task 8/9/10).
    """
    time.sleep(0.6)
    lowered = query.lower()

    if any(kw in lowered for kw in ("phở", "bitcoin", "nonsense", "xyzabc")):
        return {
            "answer": "Tôi không thể xác minh thông tin này từ nguồn hiện có.",
            "sources": [], "retrieval_source": "none", "fallback_triggered": False,
            "citation_check": {"cited_docs": [], "hallucinated_citations": 0, "coverage": 0.0, "uncited_claims_ratio": 0.0, "refused": True},
            "refused": True,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 420.0},
            "model": "demo-mode",
        }

    if "ký túc xá" in lowered or "chỗ ở" in lowered:
        return {
            "answer": (
                f"[DEMO — mô phỏng PageIndex fallback] Về \"{query}\": theo cấu trúc tài liệu, "
                "RMIT không có ký túc xá trong khuôn viên trường nhưng có danh sách chỗ ở gợi ý "
                "cho sinh viên quốc tế [Doc 1: Accommodation — RMIT Vietnam]."
            ),
            "sources": [{
                "rank": 1, "content": "Nội dung mẫu minh họa fallback — không phải dữ liệu thật.",
                "score": 0.0164, "score_type": "rank_based_synthetic", "gating_score": 0.3421,
                "fallback_triggered": True, "source": "pageindex",
                "metadata": {
                    "doc_id": "demo-doc-2", "title": "Accommodation — RMIT Vietnam (Demo)",
                    "category": "legal", "customer_role": "buyer",
                    "source_url": "https://www.rmit.edu.vn/students/support/accommodation", "chunk_index": 0,
                },
            }],
            "retrieval_source": "pageindex", "fallback_triggered": True,
            "citation_check": {"cited_docs": [1], "hallucinated_citations": 0, "coverage": 1.0, "uncited_claims_ratio": 0.0, "refused": False},
            "refused": False,
            "usage": {"prompt_tokens": 980, "completion_tokens": 140, "latency_ms": 4200.0},
            "model": "demo-mode",
        }

    return {
        "answer": (
            f"[DEMO] Đây là câu trả lời giả lập cho câu hỏi: \"{query}\".\n\n"
            "Học phí tại RMIT Vietnam được tính theo từng học kỳ, dao động tùy chương "
            "trình đào tạo [Doc 1: Tuition Fees — RMIT Vietnam]."
        ),
        "sources": [
            {
                "rank": 1, "content": "Nội dung mẫu để kiểm tra giao diện — không phải dữ liệu thật.",
                "score": 0.6234, "score_type": "rrf_score", "gating_score": 0.7102,
                "fallback_triggered": False, "source": "hybrid",
                "metadata": {
                    "doc_id": "demo-doc-1", "title": "Tuition Fees — RMIT Vietnam (Demo)",
                    "category": "legal", "customer_role": "buyer",
                    "source_url": "https://www.rmit.edu.vn/study-at-rmit/tuition-fees", "chunk_index": 0,
                },
            },
        ],
        "retrieval_source": "hybrid",
        "fallback_triggered": False,
        "citation_check": {"cited_docs": [1], "hallucinated_citations": 0, "coverage": 1.0, "uncited_claims_ratio": 0.0, "refused": False},
        "refused": False,
        "usage": {"prompt_tokens": 1234, "completion_tokens": 210, "latency_ms": 600.0},
        "model": "demo-mode",
    }


@st.cache_data(show_spinner=False, ttl=3600)
def _cached_generate(query: str, top_k: int, customer_role: str | None, category: str | None) -> dict[str, Any]:
    """Cache kết quả sinh câu trả lời theo (query, top_k, filters) — cùng câu hỏi
    + cùng bộ lọc trả lại kết quả tức thì thay vì tốn tiền/thời gian gọi LLM lại."""
    return generate_with_citation(query, top_k=top_k, customer_role=customer_role, category=category)


def _run_pipeline(query: str, top_k: int, customer_role: str | None, category: str | None) -> dict[str, Any]:
    """Chạy pipeline với timeout tổng — model :free đôi khi treo lâu bất thường,
    không để người dùng chờ vô hạn. Chạy trong thread riêng để future.result(timeout=...)
    có thể ngắt chờ (không hủy được cuộc gọi LLM thật, nhưng UI không bị treo)."""
    if DEMO_MODE:
        return _demo_response(query)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_cached_generate, query, top_k, customer_role, category)
        try:
            return future.result(timeout=PIPELINE_TIMEOUT_SECONDS)
        except FutureTimeoutError:
            return {
                "answer": (
                    f"⏱️ Yêu cầu mất hơn {PIPELINE_TIMEOUT_SECONDS}s nên đã dừng chờ. Model miễn phí "
                    "đôi khi bị quá tải — thử lại sau ít phút, hoặc chọn model khác trong "
                    "`src/task10_generation.py`."
                ),
                "sources": [], "retrieval_source": "none", "fallback_triggered": False,
                "citation_check": {"cited_docs": [], "hallucinated_citations": 0, "coverage": 0.0, "uncited_claims_ratio": 0.0, "refused": True},
                "refused": True,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": PIPELINE_TIMEOUT_SECONDS * 1000.0},
                "model": LLM_MODEL,
            }


def _export_markdown(messages: list[dict[str, Any]]) -> str:
    """Xuất lịch sử hội thoại (kèm nguồn) ra Markdown."""
    lines = ["# Lịch sử hội thoại — University Services RAG Chatbot", ""]
    for msg in messages:
        role_label = "**Người dùng:**" if msg["role"] == "user" else "**Trợ lý:**"
        lines.append(f"{role_label} {msg['content']}\n")
        for src in msg.get("sources") or []:
            meta = src.get("metadata") or {}
            title = meta.get("title") or meta.get("source") or "Không rõ"
            url = meta.get("source_url", "")
            lines.append(f"- [{src.get('rank')}] {title}" + (f" — {url}" if url else ""))
        lines.append("")
    return "\n".join(lines)


def _export_json(messages: list[dict[str, Any]]) -> str:
    """Xuất lịch sử hội thoại (kèm nguồn) ra JSON."""
    return json.dumps(messages, ensure_ascii=False, indent=2)


# =============================================================================
# RENDER HELPERS — dùng chung cho lịch sử chat VÀ câu trả lời mới
# =============================================================================

_CATEGORY_LABEL = {"legal": "📜 legal", "news": "📰 news", "unknown": "❓ unknown"}
_ROLE_COLOR = {"buyer": "orange", "seller": "violet", "both": "gray"}


def render_result_badges(response: dict[str, Any]) -> None:
    """Badge trạng thái ngay dưới câu trả lời: nguồn retrieval, fallback, refused, citation."""
    cc = response.get("citation_check") or {}
    usage = response.get("usage") or {}

    cols = st.columns(4)
    with cols[0]:
        if response.get("retrieval_source") == "pageindex":
            st.markdown("📄 **PageIndex Fallback**")
        elif response.get("retrieval_source") == "none":
            st.markdown("🚫 **Không có nguồn**")
        else:
            st.markdown("🔀 **Hybrid Search**")
    with cols[1]:
        st.markdown(f"📊 Coverage: **{cc.get('coverage', 0.0):.0%}**")
    with cols[2]:
        st.markdown(f"⏱️ **{usage.get('latency_ms', 0):.0f} ms**")
    with cols[3]:
        st.markdown(f"🤖 `{response.get('model', 'n/a')}`")

    if response.get("fallback_triggered"):
        st.warning(
            "⚠️ Điểm tương đồng ngữ nghĩa (cosine) của kết quả tìm kiếm thấp hơn ngưỡng — "
            "hệ thống đã tự động chuyển sang tìm kiếm theo cấu trúc tài liệu (PageIndex fallback)."
        )

    if response.get("refused"):
        # Heuristic: sources có nhưng usage=0 token → khả năng cao lỗi gọi API (429/402/key sai)
        # chứ không phải LLM chủ động từ chối sau khi đọc context — không thể phân biệt chắc
        # chắn 100% vì generate_with_citation() (Task 10) đã tự bắt các lỗi này thành câu từ
        # chối chuẩn trước khi trả về app.py, không raise exception ra ngoài để phân loại trực tiếp.
        likely_api_issue = (
            response.get("sources") and usage.get("prompt_tokens", 0) == 0 and usage.get("completion_tokens", 0) == 0
        )
        if likely_api_issue:
            st.warning(
                "⚠️ Có tài liệu liên quan nhưng không sinh được câu trả lời — nhiều khả năng do lỗi "
                "gọi API (hết credit, rate limit 429, hoặc sai OPENROUTER_API_KEY). Kiểm tra `.env` "
                "hoặc xem `logs/generation.log` để biết chi tiết."
            )
        else:
            st.info(
                "ℹ️ Hệ thống không tìm thấy đủ thông tin đáng tin cậy để trả lời — "
                "đây là hành vi ĐÚNG THIẾT KẾ (tránh bịa đặt), không phải lỗi."
            )

    if cc.get("hallucinated_citations", 0) > 0:
        st.error(
            f"🔴 Phát hiện {cc['hallucinated_citations']} trích dẫn KHÔNG khớp với nguồn thật trong "
            "context — câu trả lời có thể chứa thông tin bịa đặt, cần kiểm tra lại thủ công."
        )


def render_sources(sources: list[dict[str, Any]], key_prefix: str, show_debug: bool = False) -> None:
    """Hiển thị danh sách nguồn tham khảo — dùng CHUNG cho lịch sử chat và câu trả lời mới
    (sửa lỗi 1b của template: trước đây khối này bị lặp y hệt ở 2 nơi)."""
    if not sources:
        return

    with st.expander(f"📚 Nguồn tham khảo ({len(sources)} chunks)", expanded=False):
        for src in sorted(sources, key=lambda s: s.get("rank", 0)):
            meta = src.get("metadata") or {}
            # Task 4 lưu trường này là `category`, KHÔNG phải `type` (bug 1a của template)
            category = meta.get("category") or meta.get("type") or "unknown"
            title = meta.get("title") or meta.get("source") or "Không rõ tên tài liệu"
            customer_role = meta.get("customer_role", "")
            source_url = meta.get("source_url", "")
            rank = src.get("rank", "?")

            cols = st.columns([5, 2, 2])
            cols[0].markdown(f"**[{rank}] {title}**")
            with cols[1]:
                st.badge(_CATEGORY_LABEL.get(category, category), color="blue" if category == "legal" else "green")
            with cols[2]:
                if customer_role:
                    st.badge(customer_role, color=_ROLE_COLOR.get(customer_role, "gray"))

            score_line = f"`score`: {src.get('score', 0):.4f}  (`{src.get('score_type', 'n/a')}`)"
            if show_debug:
                # 2 thang điểm KHÁC NHAU (bài học Task 7-9): score để XẾP HẠNG,
                # gating_score để QUYẾT ĐỊNH fallback — không gộp làm một.
                score_line += f"  |  `gating_score`: {src.get('gating_score', 0):.4f}"
            st.caption(score_line)

            if source_url:
                st.link_button("🔗 Xem tài liệu gốc", source_url)

            with st.expander("Xem nội dung chunk đầy đủ", expanded=False):
                st.code(src.get("content", ""), language=None, wrap_lines=True)

            st.divider()


def render_debug_panel(response: dict[str, Any], key_prefix: str) -> None:
    """Chế độ kỹ thuật: bảng chi tiết từng nguồn + token usage + citation_check đầy đủ."""
    with st.expander("🔧 Chi tiết kỹ thuật", expanded=False):
        sources = response.get("sources") or []
        if sources:
            rows = [
                {
                    "doc_id": (s.get("metadata") or {}).get("doc_id", ""),
                    "score": round(s.get("score", 0), 4),
                    "score_type": s.get("score_type", ""),
                    "gating_score": round(s.get("gating_score", 0), 4),
                    "source": s.get("source", ""),
                    "chunk_index": (s.get("metadata") or {}).get("chunk_index", ""),
                }
                for s in sorted(sources, key=lambda s: s.get("rank", 0))
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

        usage = response.get("usage") or {}
        cols = st.columns(4)
        cols[0].metric("Prompt tokens", usage.get("prompt_tokens", 0))
        cols[1].metric("Completion tokens", usage.get("completion_tokens", 0))
        cols[2].metric("Latency (ms)", f"{usage.get('latency_ms', 0):.0f}")
        cols[3].metric("Model", response.get("model", "n/a"))

        st.markdown("**citation_check:**")
        st.json(response.get("citation_check") or {})


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.title("🎓 University Services RAG")
    st.caption("Trợ lý hỏi đáp về dịch vụ và chính sách đại học (học phí, học bổng, ký túc xá, thư viện)")

    if DEMO_MODE:
        st.warning("🧪 Đang chạy ở **DEMO_MODE** — dữ liệu giả lập, không gọi ChromaDB/LLM thật.")

    st.divider()

    if not DEMO_MODE:
        st.subheader("🩺 Trạng thái hệ thống")
        if IMPORT_ERROR is not None:
            st.error("❌ Không import được module Task 9/10.")
            st.caption("→ Chạy `streamlit run app.py` từ thư mục gốc project (nơi có thư mục `src/`).")
            with st.expander("Chi tiết lỗi (debug)"):
                st.exception(IMPORT_ERROR)
        else:
            health = health_check()
            for key, label in [("chromadb", "ChromaDB (Task 4)"), ("openrouter_key", "OpenRouter API Key")]:
                c = health[key]
                if c["ok"]:
                    st.success(f"✅ {label}: {c['detail']}")
                else:
                    st.error(f"❌ {label}: {c['detail']}")
                    st.caption(f"→ {c['fix']}")
        st.divider()

    st.subheader("💡 Câu hỏi gợi ý")
    suggestions = [
        "Học phí tại RMIT Vietnam là bao nhiêu?",
        "Làm sao để đặt phòng học nhóm ở thư viện?",
        "Điều kiện xin học bổng Academic Achievement?",
        "Dịch vụ hỗ trợ chỗ ở cho sinh viên như thế nào?",
        "Cách đăng ký học phần qua myRMIT?",
    ]
    for s in suggestions:
        if st.button(s, use_container_width=True, key=f"sug_{s[:20]}"):
            st.session_state["pending_query"] = s
            st.rerun()  # sửa lỗi 1d: kích hoạt ngay thay vì chờ rerun tự nhiên kế tiếp

    st.divider()
    st.subheader("⚙️ Thiết lập")
    top_k = st.slider("Số chunks retrieval (top_k)", 3, 10, 5)

    role_choice = st.radio("Đối tượng (customer_role)", ["Tất cả", "Sinh viên (buyer)", "Nhà trường (seller)"], index=0)
    customer_role = {"Tất cả": None, "Sinh viên (buyer)": "buyer", "Nhà trường (seller)": "seller"}[role_choice]

    category_choice = st.radio("Loại tài liệu (category)", ["Tất cả", "Văn bản chính sách (legal)", "Tin tức/thông báo (news)"], index=0)
    category = {"Tất cả": None, "Văn bản chính sách (legal)": "legal", "Tin tức/thông báo (news)": "news"}[category_choice]

    show_debug = st.toggle("🔧 Chế độ kỹ thuật", value=False, help="Hiện gating_score, score_type, citation_check, token usage")

    st.divider()
    if st.button("🗑️ Xóa lịch sử chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.get("messages"):
        st.subheader("💾 Xuất hội thoại")
        col1, col2 = st.columns(2)
        col1.download_button(
            "Markdown", _export_markdown(st.session_state.messages),
            file_name="hoi_thoai.md", mime="text/markdown", use_container_width=True,
        )
        col2.download_button(
            "JSON", _export_json(st.session_state.messages),
            file_name="hoi_thoai.json", mime="application/json", use_container_width=True,
        )

    st.divider()
    st.caption("**Kiến trúc hệ thống:**")
    st.caption("Hybrid Retrieval (Semantic + BM25) → RRF Rerank → PageIndex Fallback → LLM Generation có Citation")


# =============================================================================
# SESSION STATE
# =============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None
if "is_processing" not in st.session_state:
    st.session_state.is_processing = False

# =============================================================================
# MAIN CHAT AREA
# =============================================================================

st.title("🎓 University Services RAG Chatbot")
st.caption("Hệ thống hỏi đáp thông tin dịch vụ đại học (Học phí, Học bổng, Ký túc xá, Thư viện)")

# Hiển thị lịch sử chat — ĐÂY LÀ NƠI DUY NHẤT render câu trả lời (sửa lỗi 1c:
# template cũ render trực tiếp rồi append, gây nháy nhân đôi lúc rerun kế tiếp).
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            response = msg.get("response")
            if response:
                render_result_badges(response)
            render_sources(msg.get("sources") or [], key_prefix=f"hist_{i}", show_debug=show_debug)
            if show_debug and response:
                render_debug_panel(response, key_prefix=f"hist_{i}")

# =============================================================================
# QUERY HANDLING
# =============================================================================

user_input = st.chat_input(
    "Nhập câu hỏi của bạn về chính sách/dịch vụ đại học...",
    disabled=st.session_state.is_processing or IMPORT_ERROR is not None,
)
query = user_input or st.session_state.pending_query

if query and len(query.strip()) < 3:
    st.warning("⚠️ Câu hỏi quá ngắn, vui lòng nhập ít nhất 3 ký tự.")
    query = None
    st.session_state.pending_query = None

if query and IMPORT_ERROR is None:
    st.session_state.pending_query = None
    st.session_state.is_processing = True

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        # 2 spinner theo bước: gọi retrieve() thật trước (không phải giả lập chờ)
        # để cho tiến độ thực, dù generate_with_citation() bên dưới sẽ tự retrieve
        # lại lần nữa nội bộ — không tránh được vì không được sửa Task 10, nhưng
        # chi phí thấp vì model/collection đã warm (singleton từ Task 4/5/6).
        if not DEMO_MODE and IMPORT_ERROR is None:
            with st.spinner("🔍 Đang tìm kiếm tài liệu liên quan..."):
                try:
                    retrieve(query, top_k=top_k, customer_role=customer_role, category=category)
                except Exception:  # noqa: BLE001 - chỉ là bước hiển thị tiến độ, lỗi thật sẽ lộ ở bước sau
                    pass

        with st.spinner("🤖 Đang tổng hợp câu trả lời từ LLM..."):
            try:
                response = _run_pipeline(query, top_k, customer_role, category)
            except Exception as exc:  # noqa: BLE001 - fail-soft: hiện lỗi thân thiện, không crash app
                msg_lower = str(exc).lower()
                if "401" in msg_lower or "authentic" in msg_lower:
                    hint = "API key không hợp lệ — kiểm tra lại OPENROUTER_API_KEY trong `.env`."
                elif "402" in msg_lower or "credit" in msg_lower or "quota" in msg_lower:
                    hint = "Tài khoản hết credit — đổi sang model có hậu tố `:free` trong `src/task10_generation.py`."
                elif "429" in msg_lower or "rate" in msg_lower:
                    hint = "Đang bị giới hạn tần suất (rate limit) — thử lại sau ít phút."
                elif isinstance(exc, ImportError):
                    hint = "Lỗi import module — hãy chạy `streamlit run app.py` từ thư mục gốc project."
                else:
                    hint = "Xem chi tiết lỗi bên dưới để debug."
                st.error(f"❌ Không thể sinh câu trả lời: {hint}")
                with st.expander("Chi tiết lỗi (debug)"):
                    st.exception(exc)
                response = {
                    "answer": "Đã xảy ra lỗi khi xử lý câu hỏi này.", "sources": [], "retrieval_source": "none",
                    "fallback_triggered": False,
                    "citation_check": {"cited_docs": [], "hallucinated_citations": 0, "coverage": 0.0, "uncited_claims_ratio": 0.0, "refused": True},
                    "refused": True, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0},
                    "model": LLM_MODEL,
                }

    st.session_state.messages.append({
        "role": "assistant",
        "content": response.get("answer", "Chưa thể trả lời."),
        "sources": response.get("sources", []),
        "response": response,
    })
    st.session_state.is_processing = False
    st.rerun()
