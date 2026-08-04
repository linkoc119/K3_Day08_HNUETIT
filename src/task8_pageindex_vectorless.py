"""Task 8 - Optional PageIndex vectorless fallback.

The local hybrid retriever is the primary system. PageIndex is only called when
semantic confidence is low and PAGEINDEX_API_KEY is configured.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pageindex import PageIndexClient

load_dotenv()
PROJECT_ROOT = Path(__file__).parent.parent
LEGAL_DIR = PROJECT_ROOT / "data" / "landing" / "legal"
REGISTRY_PATH = PROJECT_ROOT / "data" / "pageindex_documents.json"


def _api_key() -> str:
    return os.getenv("PAGEINDEX_API_KEY", "").strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_registry() -> dict[str, dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return {}
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_registry(registry: dict[str, dict[str, Any]]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def upload_documents(wait: bool = True, timeout: int = 600) -> dict[str, dict[str, Any]]:
    """Upload legal PDFs idempotently and persist their PageIndex document IDs."""
    key = _api_key()
    if not key:
        raise RuntimeError("PAGEINDEX_API_KEY is not configured")
    client = PageIndexClient(api_key=key)
    registry = _load_registry()
    for path in sorted(LEGAL_DIR.glob("*.pdf")):
        file_hash = _sha256(path)
        existing = registry.get(path.name, {})
        if existing.get("sha256") == file_hash and existing.get("doc_id"):
            continue
        response = client.submit_document(str(path))
        doc_id = response.get("doc_id") or response.get("id")
        if not doc_id:
            raise RuntimeError(f"PageIndex did not return doc_id for {path.name}: {response}")
        registry[path.name] = {
            "doc_id": doc_id,
            "local_path": str(path.resolve()),
            "sha256": file_hash,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "status": response.get("status", "submitted"),
        }
        _save_registry(registry)

    if wait:
        deadline = time.monotonic() + timeout
        for name, record in registry.items():
            doc_id = record.get("doc_id")
            while doc_id and time.monotonic() < deadline:
                info = client.get_document(doc_id)
                status = str(info.get("status", "")).lower()
                record["status"] = status or "unknown"
                _save_registry(registry)
                if status in {"completed", "ready", "success", "failed", "error"}:
                    break
                time.sleep(3)
    return registry


def _extract_relevant(value: Any, section: str = "") -> list[tuple[str, str]]:
    """Parse current and legacy PageIndex retrieval response shapes."""
    found: list[tuple[str, str]] = []
    if isinstance(value, list):
        for item in value:
            found.extend(_extract_relevant(item, section))
    elif isinstance(value, dict):
        current_section = str(value.get("section_title") or value.get("title") or section)
        content = value.get("relevant_content")
        if isinstance(content, str) and content.strip():
            found.append((content.strip(), current_section))
        for key, child in value.items():
            if key not in {"relevant_content", "section_title", "title"}:
                found.extend(_extract_relevant(child, current_section))
    return found


def pageindex_search(query: str, top_k: int = 5, timeout: int = 120) -> list[dict]:
    """Query uploaded PageIndex documents; return [] when the optional API is unavailable."""
    query = (query or "").strip()
    key = _api_key()
    if not key or not query or top_k <= 0:
        return []
    registry = _load_registry()
    ready_states = {"completed", "ready", "success", "retrieval_ready"}
    doc_records = [
        (name, item) for name, item in registry.items()
        if item.get("doc_id") and str(item.get("status", "")).lower() in ready_states
    ]
    if not doc_records:
        return []

    client = PageIndexClient(api_key=key)
    extracted: list[tuple[str, str, str]] = []
    for filename, record in doc_records:
        try:
            submitted = client.submit_query(doc_id=record["doc_id"], query=query)
            retrieval_id = submitted.get("retrieval_id") or submitted.get("id")
            response = submitted
            deadline = time.monotonic() + timeout
            while retrieval_id and time.monotonic() < deadline:
                response = client.get_retrieval(retrieval_id)
                status = str(response.get("status", "")).lower()
                if status in {"completed", "ready", "success", "failed", "error"}:
                    break
                time.sleep(2)
            for content, section in _extract_relevant(response.get("retrieved_nodes", response)):
                extracted.append((content, section, filename))
        except Exception:
            continue

    seen: set[str] = set()
    results: list[dict] = []
    for content, section, filename in extracted:
        key_text = content.casefold()
        if key_text in seen:
            continue
        seen.add(key_text)
        rank = len(results) + 1
        results.append({
            "content": content,
            "score": 1.0 / rank,
            "metadata": {"source": filename, "section": section, "provider": "pageindex"},
            "source": "pageindex",
        })
        if len(results) >= top_k:
            break
    return results


if __name__ == "__main__":
    if not _api_key():
        print("PAGEINDEX_API_KEY is not configured; PageIndex fallback is disabled.")
    else:
        print(upload_documents())
