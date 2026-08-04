"""
Task 2 — Crawl bài viết/thông báo về dịch vụ đại học.

Hướng dẫn:
    1. Crawl tối thiểu 5 bài viết từ trang công khai của một trường đại học.
    2. Sử dụng Crawl4AI hoặc thư viện crawling tương tự.
    3. Lưu output vào data/landing/news/
    4. Mỗi bài lưu 1 file JSON với metadata (url, title, date_crawled, content).

Cài đặt:
    pip install crawl4ai
    playwright install chromium   # bắt buộc — pip install crawl4ai KHÔNG tự tải browser binary,
                                   # thiếu bước này sẽ báo lỗi
                                   # "BrowserType.launch: Executable doesn't exist"

Nguồn đã dùng (RMIT Vietnam — rmit.edu.vn, xác thực HTTP 200 ngày viết bài):
    - library-services         : bài báo về dịch vụ thư viện trong kỷ nguyên số
    - student-support           : bài giới thiệu tính năng mới của Val (trợ lý AI học tập)
    - scholarship-announcement  : thông báo học bổng 2026
    - campus-events              : bài về hoạt động thiện nguyện sinh viên quốc tế
    - course-registration-notice: trang lịch học vụ / ngày quan trọng (đăng ký học phần)
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "news"
LOG_DIR = Path(__file__).parent.parent / "logs"

PUBLISHER = "rmit"
LANGUAGE = "en"

MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 3
PAGE_TIMEOUT_MS = 60_000
SLEEP_BETWEEN_REQUESTS_SECONDS = 2
MIN_WORD_COUNT = 50

MANIFEST_COLUMNS = [
    "doc_id", "file_name", "url", "title", "topic",
    "date_crawled", "word_count", "status", "content_sha256",
]

# Nguồn dữ liệu: RMIT Vietnam (public news/announcement pages), phủ đa dạng chủ đề.
ARTICLE_URLS: list[dict[str, str]] = [
    {
        "url": "https://www.rmit.edu.vn/news/all-news/2023/mar/promoting-library-services-in-the-digital-era-among-students",
        "topic": "library-services",
        "slug": "library-services-rmit",
    },
    {
        "url": "https://www.rmit.edu.vn/students/student-news-and-events/student-news/2026/discover-val-latest-updates-for-study",
        "topic": "student-support",
        "slug": "student-support-rmit",
    },
    {
        "url": "https://www.rmit.edu.vn/news/all-news/2026/jan/rmit-vietnam-announces-record-2026-scholarships-worth-more-than-200-billion-vnd",
        "topic": "scholarship-announcement",
        "slug": "scholarship-announcement-rmit",
    },
    {
        "url": "https://www.rmit.edu.vn/students/student-news-and-events/student-news/2026/impact-beyond-horizon-international-students-volunteer-vietnam",
        "topic": "campus-events",
        "slug": "campus-events-rmit",
    },
    {
        "url": "https://www.rmit.edu.vn/students/my-studies/important-dates-and-academic-calendar",
        "topic": "course-registration-notice",
        "slug": "course-registration-notice-rmit",
    },
]


def setup_directory() -> None:
    """Tạo thư mục data/landing/news/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/crawl_news.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task2_crawl_news")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "crawl_news.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


logger = _setup_logger()


def _sha256(text: str) -> str:
    """SHA-256 hex digest của nội dung markdown (dùng để idempotent + phát hiện trùng lặp)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    """Timestamp UTC hiện tại, dạng ISO-8601."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_title(result: Any, url: str, slug: str) -> str:
    """Lấy title theo thứ tự ưu tiên: metadata title -> thẻ <h1> -> slug từ URL."""
    metadata = getattr(result, "metadata", None) or {}
    title = (metadata.get("title") or "").strip()
    if title:
        return title

    html = getattr(result, "cleaned_html", "") or getattr(result, "html", "") or ""
    match = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.IGNORECASE | re.DOTALL)
    if match:
        h1_text = re.sub(r"<[^>]+>", "", match.group(1)).strip()
        if h1_text:
            return h1_text

    return slug.replace("-", " ").title()


def _extract_markdown(result: Any) -> str:
    """Trích markdown: ưu tiên fit_markdown, fallback raw_markdown, fallback str()."""
    md = getattr(result, "markdown", None)
    if md is None:
        return ""
    if isinstance(md, str):
        return md
    fit = getattr(md, "fit_markdown", "") or ""
    if fit.strip():
        return fit
    return getattr(md, "raw_markdown", "") or str(md)


async def crawl_article(url: str, topic: str = "", slug: str = "") -> dict[str, Any]:
    """
    Crawl một bài viết và trả về dict chứa metadata + content.

    Retry tối đa MAX_RETRIES lần (backoff cố định RETRY_BACKOFF_SECONDS) cho lỗi
    mạng/timeout. Không bao giờ raise ra ngoài — mọi lỗi được phản ánh qua field
    "status" để crawl_all() có thể tiếp tục URL kế tiếp.

    Returns:
        dict với các trường: doc_id, url, title, topic, publisher, language,
        date_crawled, date_published, content_markdown, word_count, status,
        http_code, content_sha256.
    """
    date_crawled = _now_iso()
    browser_config = BrowserConfig(headless=True)
    run_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        word_count_threshold=10,
        page_timeout=PAGE_TIMEOUT_MS,
    )

    last_error: str | None = None
    result = None
    http_code: int | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with AsyncWebCrawler(config=browser_config) as crawler:
                result = await crawler.arun(url=url, config=run_config)
            http_code = getattr(result, "status_code", None)
            if not getattr(result, "success", True):
                last_error = getattr(result, "error_message", "unknown crawl error")
                result = None
            else:
                break
        except Exception as exc:  # noqa: BLE001 - lỗi mạng/timeout không được làm dừng vòng lặp
            last_error = str(exc)
            result = None
        if attempt < MAX_RETRIES:
            await asyncio.sleep(RETRY_BACKOFF_SECONDS)

    if result is None:
        logger.error(f"✗ Crawl thất bại {url}: {last_error}")
        return {
            "doc_id": slug, "url": url, "title": "", "topic": topic,
            "publisher": PUBLISHER, "language": LANGUAGE,
            "date_crawled": date_crawled, "date_published": None,
            "content_markdown": "", "word_count": 0,
            "status": "failed", "http_code": http_code,
            "content_sha256": "",
        }

    title = _extract_title(result, url, slug)
    content_markdown = _extract_markdown(result).strip()
    word_count = len(content_markdown.split())
    metadata = getattr(result, "metadata", None) or {}
    date_published = (
        metadata.get("article:published_time")
        or metadata.get("date")
        or metadata.get("datePublished")
    )

    status = "ok"
    if http_code is not None and http_code >= 400:
        # Trang lỗi tùy chỉnh (vd 404 template) vẫn có thể chứa nhiều chữ
        # (nav, thông báo lỗi...) nên không thể chỉ dựa vào word_count.
        status = "failed"
        logger.warning(f"⚠ HTTP {http_code} (trang lỗi, không phải nội dung thật): {url}")
    elif not content_markdown or word_count < MIN_WORD_COUNT:
        status = "empty-content"
        logger.warning(f"⚠ Nội dung rỗng/quá ngắn ({word_count} từ): {url}")
    else:
        logger.info(f"✓ Crawl OK ({word_count} từ): {url}")

    return {
        "doc_id": slug,
        "url": url,
        "title": title,
        "topic": topic,
        "publisher": PUBLISHER,
        "language": LANGUAGE,
        "date_crawled": date_crawled,
        "date_published": date_published,
        "content_markdown": content_markdown,
        "word_count": word_count,
        "status": status,
        "http_code": http_code,
        "content_sha256": _sha256(content_markdown),
    }


def write_manifest(records: list[dict[str, Any]]) -> None:
    """Ghi data/landing/news/_manifest.csv tổng hợp toàn bộ bài đã crawl.

    Dùng .csv (không phải .json) để tránh nhầm lẫn với các file bài viết .json
    khi Task sau (hoặc bộ test tự động) duyệt toàn bộ *.json trong thư mục.
    """
    manifest_path = DATA_DIR / "_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow({col: rec.get(col, "") for col in MANIFEST_COLUMNS})
    logger.info(f"✓ Đã ghi manifest: {manifest_path} ({len(records)} dòng)")


async def crawl_all() -> list[dict[str, Any]]:
    """Crawl toàn bộ bài viết trong ARTICLE_URLS.

    Idempotent: nếu file JSON đã tồn tại và content_sha256 trùng, bỏ qua (in SKIP).
    1 URL lỗi không làm dừng vòng lặp — lỗi được log và ghi vào manifest với status="failed".
    """
    setup_directory()
    records: list[dict[str, Any]] = []

    for i, entry in enumerate(ARTICLE_URLS, 1):
        url, topic, slug = entry["url"], entry["topic"], entry["slug"]
        filename = f"{slug}.json"
        filepath = DATA_DIR / filename

        logger.info(f"[{i}/{len(ARTICLE_URLS)}] Crawling: {url}")

        if filepath.exists():
            try:
                existing = json.loads(filepath.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                existing = None
            if existing is not None:
                article = await crawl_article(url, topic, slug)
                if article["content_sha256"] == existing.get("content_sha256"):
                    logger.info(f"  SKIP (không đổi): {filename}")
                    article["file_name"] = filename
                    records.append(article)
                    await asyncio.sleep(SLEEP_BETWEEN_REQUESTS_SECONDS)
                    continue
        else:
            article = await crawl_article(url, topic, slug)

        article["file_name"] = filename
        filepath.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"  ✓ Saved: {filepath}")
        records.append(article)

        await asyncio.sleep(SLEEP_BETWEEN_REQUESTS_SECONDS)

    write_manifest(records)
    return records


REQUIRED_FIELDS = {"doc_id", "url", "title", "topic", "content_markdown", "word_count", "status", "content_sha256"}


def validate() -> list[dict[str, Any]]:
    """Kiểm tra các file JSON trong DATA_DIR, in bảng tổng kết.

    PASS khi: file tồn tại, JSON parse được, đủ trường bắt buộc, word_count >= 50.
    Cảnh báo nếu số bài PASS < 5. Phát hiện trùng nội dung qua content_sha256.
    """
    files = sorted(DATA_DIR.glob("*.json"))

    seen_hashes: dict[str, str] = {}
    results: list[dict[str, Any]] = []

    print(f"\n{'File':<40} {'Title':<42} {'Từ':>6} {'Status':<14} Kết quả")
    print("-" * 110)

    for filepath in files:
        try:
            data = json.loads(filepath.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"{filepath.name:<40} {'<parse-error>':<42} {'-':>6} {'error':<14} FAIL")
            results.append({"file_name": filepath.name, "status": "FAIL", "notes": str(exc)})
            continue

        missing = REQUIRED_FIELDS - data.keys()
        word_count = data.get("word_count", 0)
        sha = data.get("content_sha256", "")

        is_pass = not missing and word_count >= MIN_WORD_COUNT and data.get("status") == "ok"

        dup_note = ""
        if sha:
            if sha in seen_hashes:
                dup_note = f"duplicate-of:{seen_hashes[sha]}"
                is_pass = False
            else:
                seen_hashes[sha] = filepath.name

        title_short = (data.get("title", "") or "")[:40]
        status_label = "PASS" if is_pass else "FAIL"
        results.append({
            "file_name": filepath.name, "title": data.get("title", ""),
            "word_count": word_count, "status": data.get("status", ""),
            "pass": is_pass, "notes": missing or dup_note,
        })
        print(f"{filepath.name:<40} {title_short:<42} {word_count:>6} {data.get('status', ''):<14} {status_label}")

    n_pass = sum(1 for r in results if r.get("pass"))
    print("-" * 110)
    print(f"Tổng kết: {n_pass}/{len(results)} PASS")
    if n_pass < 5:
        print(f"⚠ Cảnh báo: chỉ {n_pass}/5 bài đạt PASS (yêu cầu tối thiểu 5 bài).")

    return results


if __name__ == "__main__":
    if not ARTICLE_URLS:
        print("⚠ Hãy điền ARTICLE_URLS trước khi chạy!")
        print("Gợi ý: tìm trang thông báo/sự kiện trên trang chính thức của trường đại học")
    else:
        start = time.time()
        asyncio.run(crawl_all())
        validate()
        logger.info(f"Hoàn tất trong {time.time() - start:.1f}s")
