"""Task 10 - Grounded answer generation with inline citations."""
from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from .task9_retrieval_pipeline import retrieve

load_dotenv()
TOP_K = 5
TOP_P = 0.9
TEMPERATURE = 0.2
LLM_MODEL = os.getenv("OPENAI_MODEL", "cx/gpt-5.4")
REFUSAL = "I cannot verify this information"

SYSTEM_PROMPT = """Bạn là trợ lý hỏi đáp về chính sách và dịch vụ đại học.
Quy tắc bắt buộc:
1. Chỉ sử dụng bằng chứng trong CONTEXT; tuyệt đối không tự bổ sung kiến thức.
2. Mỗi khẳng định thực tế phải có trích dẫn dạng [Nguồn, Năm]. Nếu nguồn không có năm, dùng [Nguồn].
3. Nếu CONTEXT không đủ bằng chứng, trả lời đúng câu: I cannot verify this information
4. Trả lời bằng tiếng Việt, ngắn gọn và rõ ràng.
5. Không trích dẫn nguồn không xuất hiện trong CONTEXT."""


def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """Put the most relevant chunks at prompt edges to reduce lost-in-the-middle."""
    if len(chunks) <= 2:
        return list(chunks)
    return list(chunks[::2]) + list(chunks[1::2])[::-1]


def format_context(chunks: list[dict]) -> str:
    """Format evidence with source, URL and stable chunk labels for citations."""
    blocks = []
    for index, chunk in enumerate(chunks, 1):
        metadata = chunk.get("metadata") or {}
        source = metadata.get("title") or metadata.get("source") or f"Nguồn {index}"
        year = metadata.get("year") or metadata.get("published_year") or ""
        category = metadata.get("category") or metadata.get("type") or "unknown"
        citation = f"{source}, {year}" if year else str(source)
        source_url = metadata.get("source_url") or ""
        chunk_id = f"{metadata.get('doc_id', '')}::{metadata.get('chunk_index', '')}"
        blocks.append(
            f"[TÀI LIỆU {index} | Trích dẫn: {citation} | Loại: {category} | "
            f"Chunk: {chunk_id} | URL: {source_url}]\n"
            f"{chunk.get('content', '').strip()}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_from_chunks(query: str, chunks: list[dict],
                         conversation_history: list[dict[str, Any]] | None = None) -> dict:
    """Generate a grounded answer from an explicitly supplied evidence list."""
    if not chunks:
        return {"answer": REFUSAL, "sources": [], "retrieval_source": "none"}
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return {"answer": REFUSAL, "sources": chunks,
                "retrieval_source": chunks[0].get("source", "hybrid")}

    context = format_context(reorder_for_llm(chunks))
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if conversation_history:
        for item in conversation_history[-6:]:
            role, content = item.get("role"), item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nCÂU HỎI:\n{query}"})

    client = OpenAI(
        api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL") or None, timeout=90.0
    )
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", LLM_MODEL),
        messages=messages,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=700,
    )
    answer = (response.choices[0].message.content or "").strip() or REFUSAL
    return {
        "answer": answer,
        "sources": chunks,
        "retrieval_source": chunks[0].get("source", "hybrid"),
    }


def generate_with_citation(query: str, top_k: int = TOP_K,
                           conversation_history: list[dict[str, Any]] | None = None) -> dict:
    """End-to-end retrieval and citation-grounded generation."""
    query = (query or "").strip()
    if not query:
        return {"answer": REFUSAL, "sources": [], "retrieval_source": "none"}
    return generate_from_chunks(
        query, retrieve(query, top_k=top_k), conversation_history=conversation_history
    )