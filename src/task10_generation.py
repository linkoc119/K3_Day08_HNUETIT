"""
Task 10 — Generation Có Citation.

Hướng dẫn:
    1. Chọn top_k, top_p phù hợp (giải thích lý do)
    2. Sắp xếp lại chunks sau reranking để tránh "lost in the middle"
    3. Inject context vào prompt
    4. Yêu cầu LLM trả lời có citation
    5. Nếu không đủ evidence → "I cannot verify this information"

Gợi ý LLM: OpenRouter có nhiều model gắn hậu tố ":free" không tính phí — xem
https://openrouter.ai/models?max_price=0 — phù hợp nếu chưa có credit trả phí.
Base URL: "https://openrouter.ai/api/v1", dùng chung interface với OpenAI SDK.

Chạy:
    python src/task10_generation.py

    src/ đã có __init__.py (dùng chung bởi Task 5-9 và bộ test chấm điểm qua
    `from src.taskN_... import ...`). Module này dùng pattern import try/except
    giống Task 9 (thử `from src.task9...` trước, fallback `from task9...`) nên
    chạy được CẢ hai cách: trực tiếp `python src/task10_generation.py` LẪN
    import qua package `from src.task10_generation import generate_with_citation`
    — không cần `python -m`.
"""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    AuthenticationError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

load_dotenv()

try:
    from src.task9_retrieval_pipeline import retrieve
except ImportError:
    from task9_retrieval_pipeline import retrieve  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).parent.parent
LOG_DIR = PROJECT_ROOT / "logs"


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/generation.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task10_generation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "generation.log", encoding="utf-8")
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
# CONFIGURATION — Giải thích lựa chọn
# =============================================================================

# top_k=5: 5 chunk × ~800 ký tự ≈ 4000 ký tự ≈ 1000-1400 token — đủ evidence
# cho hầu hết câu hỏi mà chưa chạm ngưỡng "lost in the middle" (context quá dài
# khiến LLM bỏ sót thông tin ở giữa).
TOP_K = 5

# temperature=0.1: RAG có trích dẫn cần câu trả lời TÁI LẬP ĐƯỢC — cùng câu hỏi,
# cùng context phải cho cùng đáp án. Với generation có citation, "sáng tạo"
# (temperature cao) là RỦI RO gây bịa đặt, không phải giá trị cần tối ưu như ở
# các tác vụ sinh văn bản tự do (viết truyện, brainstorm...).
TEMPERATURE = 0.1

# top_p=0.9: giữ nguyên giá trị mặc định phổ biến, NHƯNG lưu ý: khi temperature
# đã rất thấp (0.1), phân phối xác suất token gần như đã dồn hết vào 1-2 token
# có xác suất cao nhất, nên top_p=0.9 hầu như KHÔNG còn tác dụng lọc gì thêm —
# 2 tham số không độc lập với nhau như cách diễn giải "đủ diverse nhưng không
# quá random" (comment cũ) ngụ ý.
TOP_P = 0.9

# LLM_MODEL: model :free trên OpenRouter — chạy được khi chưa có credit trả phí.
# Model free thường tuân thủ định dạng output (JSON, citation format...) kém
# ổn định hơn model trả phí — đây chính là lý do extract_citations() phải kiểm
# chứng độc lập thay vì tin tưởng mù quáng câu trả lời của LLM.
LLM_MODEL = "openai/gpt-oss-20b:free"

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = [2, 4, 8]
REQUEST_TIMEOUT_SECONDS = 60

# MAX_CONTEXT_CHARS=12000: ước lượng ~4 ký tự/token, 12000 ký tự ≈ 3000 token —
# đủ cho system prompt + top_k*800 ký tự context (~4000) + câu hỏi mà vẫn an
# toàn cho các model :free thường có context window nhỏ (nhiều model chỉ 4k-8k token).
MAX_CONTEXT_CHARS = 12000

REFUSAL_ANSWER = "Tôi không thể xác minh thông tin này từ nguồn hiện có."
REFUSAL_PATTERNS = ["không thể xác minh", "cannot verify", "not verify this information"]

# Khớp ĐÚNG định dạng "[Doc N: ...]" dùng trong format_context() — 2 nơi PHẢI
# thống nhất 1 quy ước duy nhất, nếu không LLM sẽ tự chế định dạng khác.
CITATION_RE = re.compile(r"\[Doc\s+(\d+)(?::[^\]]*)?\]")


# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = """Bạn là trợ lý trả lời câu hỏi về dịch vụ và chính sách đại học
(học phí, học bổng, ký túc xá, thư viện, đăng ký học phần).

Quy tắc bắt buộc:
1. Chỉ sử dụng thông tin từ context được cung cấp — KHÔNG bịa đặt.
2. Mỗi khẳng định phải có trích dẫn ngay sau, đúng định dạng [Doc N: <tiêu đề>],
   ví dụ [Doc 2: Tuition Fees RMIT]. CHỈ được cite số N có thật trong context —
   TUYỆT ĐỐI không tự tạo số Document mới không tồn tại.
3. Nếu context không đủ thông tin để trả lời TOÀN BỘ câu hỏi → trả lời phần
   biết được (kèm citation), và nói rõ phần nào KHÔNG xác minh được, thay vì
   từ chối toàn bộ hoặc bịa nốt phần còn thiếu. Chỉ khi context hoàn toàn không
   liên quan tới câu hỏi mới trả lời đúng nguyên văn: "Tôi không thể xác minh
   thông tin này từ nguồn hiện có."
4. Trả lời BẰNG NGÔN NGỮ CỦA CÂU HỎI (câu hỏi tiếng Anh → trả lời tiếng Anh,
   câu hỏi tiếng Việt → trả lời tiếng Việt) — corpus song ngữ, người hỏi có thể
   dùng cả hai ngôn ngữ.
5. Với số tiền, ngày tháng, deadline: trích NGUYÊN VĂN từ context — không làm
   tròn số, không tự quy đổi tiền tệ, không suy luận hay mở rộng ngoài context."""


# =============================================================================
# DOCUMENT REORDERING (tránh lost in the middle)
# =============================================================================

def reorder_for_llm(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Sắp xếp chunks để giảm hiệu ứng "lost in the middle" (Liu et al., 2023):
    LLM có xu hướng nhớ tốt thông tin ở ĐẦU và CUỐI prompt, dễ bỏ sót thông tin
    nằm ở GIỮA. Chiến lược: đặt chunk quan trọng nhất ở đầu VÀ gần cuối, chunk
    kém quan trọng hơn dồn vào giữa.

    Input order (theo score giảm dần):  [1, 2, 3, 4, 5]
    Output order:                        [1, 3, 5, 4, 2]
    (tốt nhất đầu tiên, giữa là các hạng thấp, hạng nhì đặt cuối cùng)

    TRUNG THỰC: đây là heuristic rút ra từ nghiên cứu trên context RẤT DÀI
    (hàng chục nghìn token). Với top_k=5 chunk ngắn (~4000 ký tự tổng), context
    của ta còn xa mới chạm ngưỡng mà hiệu ứng lost-in-the-middle thể hiện rõ —
    tác dụng thực tế của việc reorder ở quy mô này CÓ THỂ KHÔNG ĐO ĐƯỢC (xem
    A/B test trong __main__). Vẫn áp dụng vì không có chi phí phụ và là chuẩn
    bị tốt nếu top_k tăng lên sau này.

    Args:
        chunks: List đã sort theo score giảm dần (từ retrieve()).

    Returns:
        List đã sắp xếp lại. len<=2 trả nguyên (không có "giữa" để dồn); [] trả [].
    """
    if len(chunks) <= 2:
        return list(chunks)

    front = chunks[::2]  # index 0, 2, 4, ... -> đầu
    back = chunks[1::2]  # index 1, 3, 5, ... -> cuối (đảo ngược)
    return front + back[::-1]


# =============================================================================
# CONTEXT FORMATTING
# =============================================================================

def format_context(chunks: list[dict[str, Any]]) -> str:
    """
    Format chunks thành context string cho prompt.

    Nhãn [Doc N: <title>] đánh số THEO THỨ TỰ trong `chunks` — tức là thứ tự
    SAU KHI đã gọi reorder_for_llm() nếu có, để khớp với thứ tự thật LLM nhìn
    thấy trong prompt (chứ không phải thứ tự score gốc).

    LƯU Ý QUAN TRỌNG (side effect có chủ đích): nếu tổng context vượt
    MAX_CONTEXT_CHARS, hàm này MUTATE trực tiếp list `chunks` truyền vào (pop
    bớt chunk có score thấp nhất) — để caller (generate_with_citation()) có
    cùng một list phản ánh ĐÚNG những chunk thực sự đã đưa vào context, dùng
    cho cả `sources` trả về lẫn extract_citations() sau đó. Vì signature phải
    giữ nguyên `-> str` (không trả thêm list), đây là cách duy nhất để caller
    biết chunk nào đã bị cắt mà không cần đổi kiểu trả về.

    Trường metadata dùng đúng tên Task 4 lưu (`category`), KHÔNG phải `type`
    như comment mẫu — có fallback nếu thiếu.

    Args:
        chunks: List of {'content', 'metadata', 'score', ...}.

    Returns:
        Context string, các khối cách nhau bằng "\\n---\\n".
    """
    if not chunks:
        return ""

    total_len = sum(len(c.get("content", "")) for c in chunks)
    n_dropped = 0
    while total_len > MAX_CONTEXT_CHARS and len(chunks) > 1:
        worst_idx = min(range(len(chunks)), key=lambda i: chunks[i].get("score", 0.0))
        chunks.pop(worst_idx)
        n_dropped += 1
        total_len = sum(len(c.get("content", "")) for c in chunks)

    if n_dropped:
        logger.warning(f"⚠ Context vượt {MAX_CONTEXT_CHARS} ký tự, đã cắt {n_dropped} chunk điểm thấp nhất.")

    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata") or {}
        title = meta.get("title") or meta.get("source") or f"Document {i}"
        category = meta.get("category") or meta.get("type") or "unknown"
        publisher = meta.get("publisher", "")
        customer_role = meta.get("customer_role", "")
        source_url = meta.get("source_url", "")

        meta_bits = [f"category={category}"]
        if publisher:
            meta_bits.append(f"publisher={publisher}")
        if customer_role:
            meta_bits.append(f"customer_role={customer_role}")
        meta_line = "(" + ", ".join(meta_bits) + ")"

        header = f"[Doc {i}: {title}]\n{meta_line}"
        if source_url:
            header += f"\nsource_url: {source_url}"

        parts.append(f"{header}\n{chunk.get('content', '')}")

    return "\n\n---\n\n".join(parts)


# =============================================================================
# CITATION VERIFICATION
# =============================================================================

def extract_citations(answer: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Kiểm chứng câu trả lời của LLM — KHÔNG tin tưởng mù quáng rằng LLM đã cite
    đúng, đặc biệt với model :free (tuân thủ định dạng kém ổn định hơn).

    Args:
        answer: câu trả lời của LLM.
        chunks: chunk THỰC SỰ đã đưa vào context (đúng bản sau khi
            format_context() có thể đã cắt bớt — xem lưu ý ở format_context()),
            đúng thứ tự đánh số Doc N.

    Returns:
        {
            'cited_docs': list[int],           # số Doc hợp lệ (1..len(chunks)) xuất hiện trong answer, dedupe+sort
            'hallucinated_citations': int,      # số lần cite Doc N KHÔNG tồn tại (N<1 hoặc N>len(chunks))
            'coverage': float,                  # |cited_docs| / len(chunks) — thấp quá nghĩa là top_k dư
            'uncited_claims_ratio': float,       # tỉ lệ câu (tách theo . ! ?) không có citation nào
            'refused': bool,                     # answer khớp mẫu từ chối
        }
    """
    n_docs = len(chunks)
    cited_numbers = [int(m.group(1)) for m in CITATION_RE.finditer(answer)]
    cited_docs = sorted({n for n in cited_numbers if 1 <= n <= n_docs})
    hallucinated = sum(1 for n in cited_numbers if n < 1 or n > n_docs)

    coverage = len(cited_docs) / n_docs if n_docs else 0.0

    sentences = [s.strip() for s in re.split(r"[.!?]+", answer) if s.strip()]
    if sentences:
        uncited = sum(1 for s in sentences if not CITATION_RE.search(s))
        uncited_ratio = uncited / len(sentences)
    else:
        uncited_ratio = 0.0

    lowered = answer.lower()
    refused = any(p in lowered for p in REFUSAL_PATTERNS)

    return {
        "cited_docs": cited_docs,
        "hallucinated_citations": hallucinated,
        "coverage": round(coverage, 4),
        "uncited_claims_ratio": round(uncited_ratio, 4),
        "refused": refused,
    }


# =============================================================================
# GENERATION
# =============================================================================

def _call_llm_with_retry(
    client: OpenAI, model: str, messages: list[dict[str, str]], temperature: float, top_p: float
):
    """Gọi LLM, retry exponential backoff (2s/4s/8s) cho lỗi tạm thời
    (429 rate-limit thật, mất kết nối, 5xx). Bắt riêng và KHÔNG retry:
    401 (key sai), 402/403 (hết credit), 404 (model id không tồn tại) — đây là
    lỗi cấu hình, retry vô ích và chỉ tốn thời gian."""
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, temperature=temperature, top_p=top_p,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except AuthenticationError as exc:
            raise RuntimeError(f"API key không hợp lệ (401 Unauthorized): {exc}") from exc
        except PermissionDeniedError as exc:
            raise RuntimeError(f"Hết credit hoặc không có quyền dùng model (402/403): {exc}") from exc
        except NotFoundError as exc:
            raise RuntimeError(f"Model '{model}' không tồn tại (404): {exc}") from exc
        except RateLimitError as exc:
            msg = str(exc).lower()
            if "quota" in msg or "credit" in msg or "insufficient" in msg:
                # hết credit thật (một số provider trả 429 cho cả trường hợp này) — retry vô ích
                raise RuntimeError(f"Hết credit/quota (429, không phải rate-limit tạm thời): {exc}") from exc
            last_exc = exc
            if attempt < MAX_RETRIES - 1:
                logger.warning(f"⚠ 429 rate-limit tạm thời, thử lại sau {RETRY_BACKOFF_SECONDS[attempt]}s (lần {attempt + 1}/{MAX_RETRIES})...")
                time.sleep(RETRY_BACKOFF_SECONDS[attempt])
        except APIConnectionError as exc:
            last_exc = exc
            if attempt < MAX_RETRIES - 1:
                logger.warning(f"⚠ Lỗi kết nối, thử lại sau {RETRY_BACKOFF_SECONDS[attempt]}s (lần {attempt + 1}/{MAX_RETRIES})...")
                time.sleep(RETRY_BACKOFF_SECONDS[attempt])
        except Exception as exc:  # noqa: BLE001 - 5xx và các lỗi tạm thời khác từ APIStatusError
            status = getattr(exc, "status_code", None)
            if status is not None and 500 <= status < 600 and attempt < MAX_RETRIES - 1:
                last_exc = exc
                logger.warning(f"⚠ Lỗi server {status}, thử lại sau {RETRY_BACKOFF_SECONDS[attempt]}s...")
                time.sleep(RETRY_BACKOFF_SECONDS[attempt])
            else:
                raise RuntimeError(f"Lỗi gọi LLM: {exc}") from exc

    raise RuntimeError(f"Gọi LLM thất bại sau {MAX_RETRIES} lần thử: {last_exc}")


def generate_with_citation(
    query: str,
    top_k: int = TOP_K,
    customer_role: str | None = None,
    category: str | None = None,
    model: str = LLM_MODEL,
    return_prompt: bool = False,
) -> dict[str, Any]:
    """
    End-to-end RAG generation có citation.

    Pipeline:
        1. retrieve() (Task 9) → chunks
        2. Nếu chunks rỗng → từ chối NGAY, KHÔNG gọi LLM (không context thì gọi
           LLM chỉ tổ mời bịa đặt)
        3. reorder_for_llm() → format_context() (có thể cắt bớt nếu quá dài)
        4. Build prompt, gọi LLM (OpenRouter, retry cho lỗi tạm thời)
        5. extract_citations() kiểm chứng độc lập câu trả lời
        6. Trả kết quả thống nhất

    Args:
        query: câu hỏi.
        top_k: số chunk lấy từ Task 9.
        customer_role: truyền xuống Task 9 ("buyer"|"seller"|"both"|None).
        category: truyền xuống Task 9 ("legal"|"news"|None).
        model: OpenRouter model id.
        return_prompt: True → trả prompt đã dựng thay vì gọi LLM (debug).

    Returns:
        {'answer', 'sources', 'retrieval_source', 'fallback_triggered',
        'citation_check', 'refused', 'usage': {'prompt_tokens',
        'completion_tokens', 'latency_ms'}, 'model'}
    """
    t_start = time.perf_counter()

    chunks = retrieve(query, top_k=top_k, customer_role=customer_role, category=category)

    if not chunks:
        latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
        logger.info(f'Query: "{query[:60]}" | refused=True (không có chunk nào từ retrieve()) | {latency_ms}ms')
        return {
            "answer": REFUSAL_ANSWER,
            "sources": [],
            "retrieval_source": "none",
            "fallback_triggered": False,
            "citation_check": extract_citations(REFUSAL_ANSWER, []),
            "refused": True,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": latency_ms},
            "model": model,
        }

    retrieval_source = chunks[0].get("source", "hybrid")
    fallback_triggered = chunks[0].get("fallback_triggered", False)

    reordered = reorder_for_llm(chunks)
    context = format_context(reordered)  # có thể mutate `reordered` nếu bị cắt bớt

    user_message = f"Context:\n{context}\n\n---\n\nQuestion: {query}"

    if return_prompt:
        return {
            "answer": "",
            "sources": reordered,
            "retrieval_source": retrieval_source,
            "fallback_triggered": fallback_triggered,
            "citation_check": {},
            "refused": False,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": round((time.perf_counter() - t_start) * 1000, 1)},
            "model": model,
            "prompt": {"system": SYSTEM_PROMPT, "user": user_message},
        }

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        logger.error("✗ Thiếu OPENROUTER_API_KEY trong .env.")
        latency_ms = round((time.perf_counter() - t_start) * 1000, 1)
        return {
            "answer": REFUSAL_ANSWER,
            "sources": reordered,
            "retrieval_source": retrieval_source,
            "fallback_triggered": fallback_triggered,
            "citation_check": extract_citations(REFUSAL_ANSWER, reordered),
            "refused": True,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": latency_ms},
            "model": model,
        }

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    try:
        response = _call_llm_with_retry(
            client, model,
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message}],
            TEMPERATURE, TOP_P,
        )
        answer = response.choices[0].message.content or ""
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
    except Exception as exc:  # noqa: BLE001 - entry point cuối pipeline, fail-soft: trả câu từ chối thay vì raise
        logger.error(f"✗ Lỗi gọi LLM cho query \"{query[:60]}\": {exc}")
        answer = REFUSAL_ANSWER
        prompt_tokens = completion_tokens = 0

    citation_check = extract_citations(answer, reordered)
    latency_ms = round((time.perf_counter() - t_start) * 1000, 1)

    result = {
        "answer": answer,
        "sources": reordered,
        "retrieval_source": retrieval_source,
        "fallback_triggered": fallback_triggered,
        "citation_check": citation_check,
        "refused": citation_check["refused"],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "latency_ms": latency_ms},
        "model": model,
    }

    logger.info(
        f'Query: "{query[:60]}" | model={model} | tokens_in={prompt_tokens} tokens_out={completion_tokens} | '
        f"latency={latency_ms}ms | coverage={citation_check['coverage']} "
        f"hallucinated={citation_check['hallucinated_citations']} refused={result['refused']}"
    )
    return result


def _generate_for_ab(query: str, skip_reorder: bool) -> dict[str, Any]:
    """Biến thể tối giản của generate_with_citation() cho A/B test reorder ở
    __main__ — không phải API công khai của module."""
    chunks = retrieve(query, top_k=TOP_K)
    if not chunks:
        return {"answer": REFUSAL_ANSWER, "citation_check": extract_citations(REFUSAL_ANSWER, [])}

    ordered = list(chunks) if skip_reorder else reorder_for_llm(list(chunks))
    context = format_context(ordered)
    user_message = f"Context:\n{context}\n\n---\n\nQuestion: {query}"

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return {"answer": REFUSAL_ANSWER, "citation_check": extract_citations(REFUSAL_ANSWER, ordered)}

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    try:
        resp = _call_llm_with_retry(
            client, LLM_MODEL,
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message}],
            TEMPERATURE, TOP_P,
        )
        answer = resp.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001
        logger.error(f"✗ Lỗi A/B test reorder: {exc}")
        answer = REFUSAL_ANSWER

    return {"answer": answer, "citation_check": extract_citations(answer, ordered)}


if __name__ == "__main__":
    # Assert kiểm chứng ví dụ reorder trong đề bài
    dummy = [{"id": i} for i in [1, 2, 3, 4, 5]]
    reordered_dummy = reorder_for_llm(dummy)
    assert [d["id"] for d in reordered_dummy] == [1, 3, 5, 4, 2], f"reorder sai: {reordered_dummy}"
    print("✓ assert reorder_for_llm([1,2,3,4,5]) == [1,3,5,4,2] PASS")

    test_queries = [
        "Học phí tại RMIT Vietnam là bao nhiêu?",
        "Làm sao để đặt phòng học nhóm ở thư viện?",
        "Sinh viên quốc tế có những học bổng nào?",
        "Cách nấu phở bò ngon?",  # lạc đề — phải refused=True
        "Học phí RMIT và học phí Harvard chênh nhau bao nhiêu?",  # một phần
        "What scholarships are available?",  # tiếng Anh
    ]

    summary_rows = []
    for q in test_queries:
        print(f"\n{'=' * 70}\nQ: {q}\n{'=' * 70}")
        result = generate_with_citation(q)
        print(f"\nA: {result['answer']}")
        print(f"\n[Sources: {len(result['sources'])} chunks | via {result['retrieval_source']} | fallback={result['fallback_triggered']}]")
        cc = result["citation_check"]
        print(
            f"Citation check: coverage={cc['coverage']} hallucinated={cc['hallucinated_citations']} "
            f"uncited_ratio={cc['uncited_claims_ratio']} refused={result['refused']}"
        )
        if cc["hallucinated_citations"] > 0:
            print("🔴 CẢNH BÁO: có citation bịa (Document không tồn tại trong context)!")
        summary_rows.append({
            "query": q, "refused": result["refused"], "n_sources": len(result["sources"]),
            "coverage": cc["coverage"], "hallucinated": cc["hallucinated_citations"],
            "latency_ms": result["usage"]["latency_ms"],
        })

    # --- A/B test: có / không reorder ---
    print(f"\n{'=' * 70}\nA/B Test — reorder_for_llm() có tác dụng gì?")
    ab_query = "Học phí tại RMIT Vietnam là bao nhiêu?"
    with_reorder = _generate_for_ab(ab_query, skip_reorder=False)
    without_reorder = _generate_for_ab(ab_query, skip_reorder=True)

    print(f"\nQuery: \"{ab_query}\"")
    print(f"\n[CÓ reorder] {with_reorder['answer']}")
    print(f"  citation_check: {with_reorder['citation_check']}")
    print(f"\n[KHÔNG reorder] {without_reorder['answer']}")
    print(f"  citation_check: {without_reorder['citation_check']}")

    same_answer = with_reorder["answer"].strip() == without_reorder["answer"].strip()
    print(
        f"\nNhận xét: {'Câu trả lời GIỐNG HỆT nhau — với top_k=5 chunk ngắn, reorder không tạo khác biệt đo được ở lần chạy này.' if same_answer else 'Câu trả lời KHÁC NHAU giữa 2 cấu hình — xem chi tiết citation_check ở trên để đánh giá bên nào tốt hơn.'}"
    )

    # --- Bảng tổng kết ---
    print(f"\n{'=' * 70}\nBảng tổng kết")
    print(f"{'Query':<55} {'Refused':<8} {'#Src':>5} {'Coverage':>9} {'Halluc.':>8} {'Latency(ms)':>12}")
    print("-" * 100)
    for row in summary_rows:
        print(
            f"{row['query'][:53]:<55} {str(row['refused']):<8} {row['n_sources']:>5} "
            f"{row['coverage']:>9.3f} {row['hallucinated']:>8} {row['latency_ms']:>12.1f}"
        )
