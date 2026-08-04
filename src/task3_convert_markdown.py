"""
Task 3 — Convert toàn bộ file trong data/landing/ thành Markdown.

Sử dụng MarkItDown của Microsoft:
    https://github.com/microsoft/markitdown

Cài đặt:
    pip install "markitdown[pdf]"
    # Lưu ý: cần extra [pdf] để convert được file PDF. Chỉ "pip install markitdown"
    # (không có extra) sẽ báo MissingDependencyException khi convert PDF, dù JSON/DOCX
    # vẫn convert bình thường.

Hướng dẫn:
    1. Scan toàn bộ file trong data/landing/ (PDF, DOCX, JSON)
    2. Convert sang Markdown
    3. Lưu vào data/standardized/ giữ nguyên cấu trúc thư mục

Chạy lại toàn bộ (bỏ qua cache mtime):
    python src/task3_convert_markdown.py --force
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from markitdown import MarkItDown, MissingDependencyException

PROJECT_ROOT = Path(__file__).parent.parent
LANDING_DIR = PROJECT_ROOT / "data" / "landing"
OUTPUT_DIR = PROJECT_ROOT / "data" / "standardized"
LOG_DIR = PROJECT_ROOT / "logs"

MD = MarkItDown()

SKIP_FILES = {"_manifest.json", "_manifest.csv"}
MIN_CHAR_COUNT_FOR_PASS = 200
MIN_CHAR_COUNT_SCANNED_PDF = 50

MANIFEST_COLUMNS = [
    "doc_id", "file_name", "source_path", "output_path", "category",
    "source_format", "char_count", "word_count", "status", "error_message", "converted_at",
]


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/convert_markdown.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task3_convert_markdown")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "convert_markdown.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


logger = _setup_logger()


def _now_iso() -> str:
    """Timestamp UTC hiện tại, dạng ISO-8601."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rel(path: Path) -> str:
    """Đường dẫn tương đối so với gốc project, dùng cho manifest (portable)."""
    return path.relative_to(PROJECT_ROOT).as_posix()


def _load_csv_manifest(path: Path) -> dict[str, dict[str, str]]:
    """Đọc _manifest.csv của Task 1/2 thành dict tra cứu theo file_name."""
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8") as f:
        return {row["file_name"]: row for row in csv.DictReader(f)}


def clean_markdown(text: str) -> str:
    """Chuẩn hóa định dạng markdown (không viết lại/tóm tắt nội dung):
    - Gộp >= 3 dòng trống liên tiếp thành 2.
    - Xóa khoảng trắng thừa cuối dòng.
    - Loại bỏ dòng lặp liên tiếp giống hệt nhau (header/footer PDF lặp mỗi trang).
    """
    if not text:
        return ""

    lines = [line.rstrip() for line in text.splitlines()]

    deduped: list[str] = []
    prev: str | None = None
    for line in lines:
        if line.strip() and line == prev:
            continue
        deduped.append(line)
        prev = line

    result_lines: list[str] = []
    blank_run = 0
    for line in deduped:
        if line == "":
            blank_run += 1
            if blank_run <= 2:
                result_lines.append(line)
        else:
            blank_run = 0
            result_lines.append(line)

    return "\n".join(result_lines).strip()


def _yaml_escape(value: Any) -> str:
    """Escape giá trị chuỗi để nhúng an toàn vào YAML front matter."""
    text = str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{text}"'


def _build_front_matter(**fields: Any) -> str:
    """Dựng khối YAML front matter từ các field không rỗng, theo thứ tự truyền vào."""
    lines = ["---"]
    for key, value in fields.items():
        if value is None or value == "":
            continue
        lines.append(f"{key}: {_yaml_escape(value)}")
    lines.append("---\n")
    return "\n".join(lines) + "\n"


def _strip_front_matter(content: str) -> str:
    """Bỏ phần front matter, trả về phần thân markdown (dùng khi đọc lại file .md cũ)."""
    if content.startswith("---\n"):
        parts = content.split("---\n", 2)
        if len(parts) == 3:
            return parts[2]
    return content


def _is_up_to_date(output_path: Path, source_path: Path, force: bool) -> bool:
    """True nếu output đã tồn tại, mới hơn source, và không bị --force ép convert lại."""
    if force or not output_path.exists():
        return False
    return output_path.stat().st_mtime >= source_path.stat().st_mtime


def convert_legal_docs(force: bool = False) -> list[dict[str, Any]]:
    """Convert PDF/DOCX files trong data/landing/legal/ sang markdown.

    Join theo file_name với _manifest.csv của Task 1 để lấy doc_id/topic/
    source_url/publisher cho front matter. Nếu không join được, dùng fallback
    (doc_id/title suy từ tên file) và in cảnh báo.
    """
    legal_dir = LANDING_DIR / "legal"
    output_dir = OUTPUT_DIR / "legal"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_lookup = _load_csv_manifest(legal_dir / "_manifest.csv")
    records: list[dict[str, Any]] = []

    for filepath in sorted(legal_dir.iterdir()):
        if filepath.name in SKIP_FILES or filepath.suffix.lower() not in (".pdf", ".docx", ".doc"):
            continue
        records.append(_convert_one_legal(filepath, manifest_lookup, output_dir, force))

    return records


def _convert_one_legal(
    filepath: Path, manifest_lookup: dict[str, dict[str, str]], output_dir: Path, force: bool
) -> dict[str, Any]:
    """Convert 1 file PDF/DOCX sang markdown + front matter, trả về bản ghi metadata."""
    output_path = output_dir / f"{filepath.stem}.md"
    source_format = filepath.suffix.lstrip(".").lower()
    converted_at = _now_iso()

    manifest_row = manifest_lookup.get(filepath.name)
    if manifest_row is None:
        logger.warning(f"⚠ manifest miss: {filepath.name}")
        doc_id = filepath.stem
        title = filepath.stem.replace("-", " ").title()
        topic, source_url, publisher, language = "", "", "", "en"
    else:
        doc_id = manifest_row["doc_id"]
        topic = manifest_row.get("topic", "")
        source_url = manifest_row.get("source_url", "")
        publisher = manifest_row.get("publisher", "")
        language = manifest_row.get("language", "en")
        title = f"{topic.replace('-', ' ').title()} — {publisher}" if topic else filepath.stem.replace("-", " ").title()

    if _is_up_to_date(output_path, filepath, force):
        logger.info(f"  SKIP (up-to-date): {filepath.name}")
        body = _strip_front_matter(output_path.read_text(encoding="utf-8"))
        return {
            "doc_id": doc_id, "file_name": output_path.name,
            "source_path": _rel(filepath), "output_path": _rel(output_path),
            "category": "legal", "source_format": source_format,
            "char_count": len(body), "word_count": len(body.split()),
            "status": "skipped", "error_message": "", "converted_at": converted_at,
        }

    logger.info(f"Converting: {filepath.name}")
    status, error_message, body = "ok", "", ""
    try:
        result = MD.convert(str(filepath))
        body = clean_markdown(result.text_content)
    except MissingDependencyException as exc:
        status, error_message = "failed", str(exc)
        logger.error(f"✗ Thiếu dependency khi convert {filepath.name}: {exc}")
        logger.error('  → Chạy: pip install "markitdown[pdf]"')
    except Exception as exc:  # noqa: BLE001 - 1 file lỗi không được làm dừng cả batch
        status, error_message = "failed", str(exc)
        logger.error(f"✗ Lỗi convert {filepath.name}: {exc}")

    front_matter = _build_front_matter(
        doc_id=doc_id, title=title, source_url=source_url, source_file=filepath.name,
        source_format=source_format, category="legal", publisher=publisher,
        language=language, converted_at=converted_at,
    )
    output_path.write_text(front_matter + body, encoding="utf-8")
    if status == "ok":
        logger.info(f"  ✓ Saved: {output_path}")

    return {
        "doc_id": doc_id, "file_name": output_path.name,
        "source_path": _rel(filepath), "output_path": _rel(output_path),
        "category": "legal", "source_format": source_format,
        "char_count": len(body), "word_count": len(body.split()),
        "status": status, "error_message": error_message, "converted_at": converted_at,
    }


def convert_news_articles(force: bool = False) -> list[dict[str, Any]]:
    """Convert JSON crawled articles trong data/landing/news/ sang markdown.

    content_markdown trong JSON vốn đã là markdown (từ Crawl4AI) nên chỉ
    passthrough, KHÔNG đưa qua MarkItDown (sẽ ra dump JSON thô).
    """
    news_dir = LANDING_DIR / "news"
    output_dir = OUTPUT_DIR / "news"
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for filepath in sorted(news_dir.iterdir()):
        if filepath.name in SKIP_FILES or filepath.suffix.lower() != ".json":
            continue
        records.append(_convert_one_news(filepath, output_dir, force))

    return records


def _convert_one_news(filepath: Path, output_dir: Path, force: bool) -> dict[str, Any]:
    """Passthrough content_markdown của 1 bài JSON sang file .md + front matter."""
    output_path = output_dir / f"{filepath.stem}.md"
    converted_at = _now_iso()

    if _is_up_to_date(output_path, filepath, force):
        logger.info(f"  SKIP (up-to-date): {filepath.name}")
        body = _strip_front_matter(output_path.read_text(encoding="utf-8"))
        doc_id = filepath.stem
        return {
            "doc_id": doc_id, "file_name": output_path.name,
            "source_path": _rel(filepath), "output_path": _rel(output_path),
            "category": "news", "source_format": "json-passthrough",
            "char_count": len(body), "word_count": len(body.split()),
            "status": "skipped", "error_message": "", "converted_at": converted_at,
        }

    logger.info(f"Converting: {filepath.name}")
    status, error_message = "ok", ""
    try:
        data = json.loads(filepath.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        data = {}
        status, error_message = "failed", str(exc)
        logger.error(f"✗ Lỗi đọc JSON {filepath.name}: {exc}")

    doc_id = data.get("doc_id", filepath.stem)
    title = data.get("title") or filepath.stem.replace("-", " ").title()
    source_url = data.get("url", "")
    topic = data.get("topic", "")
    publisher = data.get("publisher", "")
    language = data.get("language", "en")
    date_crawled = data.get("date_crawled", "")

    body_raw = data.get("content_markdown", "")
    if status == "ok" and not body_raw:
        status = "empty-content"
        logger.warning(f"⚠ content_markdown rỗng: {filepath.name}")
    body = clean_markdown(body_raw)

    front_matter = _build_front_matter(
        doc_id=doc_id, title=title, source_url=source_url, source_file=filepath.name,
        source_format="json-passthrough", category="news", publisher=publisher,
        topic=topic, language=language, date_crawled=date_crawled, converted_at=converted_at,
    )
    output_path.write_text(front_matter + body, encoding="utf-8")
    if status == "ok":
        logger.info(f"  ✓ Saved: {output_path}")

    return {
        "doc_id": doc_id, "file_name": output_path.name,
        "source_path": _rel(filepath), "output_path": _rel(output_path),
        "category": "news", "source_format": "json-passthrough",
        "char_count": len(body), "word_count": len(body.split()),
        "status": status, "error_message": error_message, "converted_at": converted_at,
    }


def write_manifest(records: list[dict[str, Any]]) -> None:
    """Ghi data/standardized/_manifest.csv tổng hợp toàn bộ file đã convert."""
    manifest_path = OUTPUT_DIR / "_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow({col: rec.get(col, "") for col in MANIFEST_COLUMNS})
    logger.info(f"✓ Đã ghi manifest: {manifest_path} ({len(records)} dòng)")


def _count_valid_inputs() -> int:
    """Đếm số file input hợp lệ trong landing/ (dùng để đối chiếu với output)."""
    legal_dir = LANDING_DIR / "legal"
    news_dir = LANDING_DIR / "news"
    n_legal = sum(
        1 for f in legal_dir.iterdir()
        if f.name not in SKIP_FILES and f.suffix.lower() in (".pdf", ".docx", ".doc")
    ) if legal_dir.exists() else 0
    n_news = sum(
        1 for f in news_dir.iterdir()
        if f.name not in SKIP_FILES and f.suffix.lower() == ".json"
    ) if news_dir.exists() else 0
    return n_legal + n_news


def validate() -> list[dict[str, Any]]:
    """Kiểm tra các file .md đã convert dựa trên _manifest.csv, in bảng tổng kết.

    PASS khi: file .md tồn tại, có front matter hợp lệ, char_count >= 200.
    char_count gần 0 với PDF -> nghi scanned PDF, ghi notes="possible-scanned-pdf".
    """
    manifest_path = OUTPUT_DIR / "_manifest.csv"
    rows: list[dict[str, str]] = []
    if manifest_path.exists():
        with manifest_path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    print(f"\n{'File':<40} {'Category':<8} {'Format':<16} {'Chars':>8} {'Words':>7} {'Status':<14} Kết quả")
    print("-" * 110)

    results: list[dict[str, Any]] = []
    total_words = 0
    n_pass = 0

    for row in rows:
        md_path = PROJECT_ROOT / row["output_path"]
        exists = md_path.exists()
        content = md_path.read_text(encoding="utf-8") if exists else ""
        has_front_matter = (
            content.startswith("---\n") and "doc_id:" in content.split("---\n", 2)[1]
            if content.count("---\n") >= 2 else False
        )
        char_count = int(row.get("char_count") or 0)
        word_count = int(row.get("word_count") or 0)
        total_words += word_count

        notes = ""
        if row.get("source_format") == "pdf" and char_count < MIN_CHAR_COUNT_SCANNED_PDF:
            notes = "possible-scanned-pdf"

        is_pass = (
            exists and has_front_matter and char_count >= MIN_CHAR_COUNT_FOR_PASS
            and row.get("status") in ("ok", "skipped") and not notes
        )
        if is_pass:
            n_pass += 1

        status_label = "PASS" if is_pass else "FAIL"
        results.append({**row, "notes": notes, "pass": is_pass})
        print(
            f"{row['file_name']:<40} {row['category']:<8} {row['source_format']:<16} "
            f"{char_count:>8} {word_count:>7} {row.get('status', ''):<14} {status_label}"
        )

    n_input = _count_valid_inputs()
    print("-" * 110)
    print(f"Tổng kết: {len(rows)} file | {n_pass} PASS | {len(rows) - n_pass} FAIL | {total_words} từ")
    if n_input != len(rows):
        print(f"⚠ Cảnh báo: số file input hợp lệ ({n_input}) khác số file đã convert ({len(rows)}).")

    return results


def convert_all() -> None:
    """Convert toàn bộ files (legal + news), ghi manifest, rồi validate."""
    parser = argparse.ArgumentParser(description="Task 3 - Convert landing zone sang Markdown")
    parser.add_argument("--force", action="store_true", help="Convert lại toàn bộ, bỏ qua cache mtime")
    args, _ = parser.parse_known_args()

    print("=" * 50)
    print("Task 3: Convert to Markdown (MarkItDown)")
    print("=" * 50)

    print("\n--- Legal Documents ---")
    legal_records = convert_legal_docs(force=args.force)

    print("\n--- News Articles ---")
    news_records = convert_news_articles(force=args.force)

    write_manifest(legal_records + news_records)
    validate()

    print("\n✓ Done! Output tại:", OUTPUT_DIR)


if __name__ == "__main__":
    convert_all()
