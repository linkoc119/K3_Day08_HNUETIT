"""
Task 2 — Crawl bài viết/thông báo chi tiết về dịch vụ đại học.

Module crawl các bài viết/trang nội dung chi tiết từ website công khai của trường đại học
(RMIT Vietnam) sử dụng quy trình 2 bước:
1. Từ URL gốc (listing page), crawl lấy tất cả liên kết (candidate links).
2. Lọc và chọn 01 trang nội dung chi tiết (detail page) đầu tiên phù hợp để crawl.

Sử dụng Crawl4AI AsyncWebCrawler với HTTP requests fallback.
Lưu kết quả vào data/landing/news/ dưới định dạng JSON với đầy đủ metadata.
"""

import asyncio
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "landing" / "news"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Configure logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("task2_crawl_news")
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


def setup_directory() -> None:
    """Tạo thư mục data/landing/news/ và logs/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    msg = f"✓ Thư mục đã sẵn sàng: {DATA_DIR}"
    logger.info(msg)
    print(msg)


# Danh sách các URL gốc (listing pages)
ROOT_LISTING_URLS: List[str] = [
    "https://www.rmit.edu.vn/news",
    "https://www.rmit.edu.vn/study-at-rmit/tuition-fees",
    "https://www.rmit.edu.vn/study-at-rmit/scholarships",
    "https://www.rmit.edu.vn/study-at-rmit/undergraduate-programs",
    "https://www.rmit.edu.vn/study-at-rmit/postgraduate-programs",
    "https://www.rmit.edu.vn/students",
]


def extract_candidate_links(html: str, base_url: str) -> List[str]:
    """Trích xuất tất cả liên kết (<a href>) từ trang listing.

    Args:
        html: Chuỗi nội dung HTML.
        base_url: URL gốc để resolve relative URL.

    Returns:
        List[str]: Danh sách tất cả URL tìm thấy.
    """
    soup = BeautifulSoup(html, "html.parser")
    links: List[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#") or href.startswith("javascript:"):
            continue
        full_url = urljoin(base_url, href)
        links.append(full_url)
    return links


def filter_candidate_links(candidate_links: List[str], base_url: str) -> List[str]:
    """Lọc danh sách liên kết để chọn bài viết/trang nội dung chi tiết.

    Quy tắc lọc:
    - Thuộc cùng domain rmit.edu.vn
    - Không phải anchor (#...)
    - Không phải javascript
    - Không phải file ảnh, css, js
    - Không phải file PDF (cho task bài viết news)
    - Không phải trang danh mục generic khác
    - Ưu tiên URL lồng sâu hơn (nested path) và chứa từ khóa bài viết chi tiết (/all-news/, /news/, ...)

    Args:
        candidate_links: Danh sách tất cả liên kết.
        base_url: URL gốc của trang listing.

    Returns:
        List[str]: Danh sách liên kết chi tiết được sắp xếp ưu tiên.
    """
    parsed_base = urlparse(base_url)
    base_path = parsed_base.path.rstrip("/")

    generic_pages = {"/students", "/alumni", "/contact-us", "/search", "/about-us", "/vi", "/en", ""}

    filtered: List[str] = []

    for url in candidate_links:
        parsed = urlparse(url)
        if "rmit.edu.vn" not in parsed.netloc:
            continue

        path = parsed.path.rstrip("/")

        # Không lấy file tĩnh & PDF cho news articles
        if any(
            path.lower().endswith(ext)
            for ext in [".pdf", ".docx", ".png", ".jpg", ".jpeg", ".gif", ".css", ".js", ".ico", ".svg"]
        ):
            continue

        if path in generic_pages:
            continue

        # Kiểm tra subpath lồng sâu hơn hoặc chứa từ khóa chi tiết
        is_nested = base_path and path.startswith(base_path + "/")
        has_content_subpath = any(
            sub in path
            for sub in [
                "/all-news/",
                "/news/",
                "/tuition-fees/",
                "/scholarships/",
                "/students/",
                "/library/",
                "/fees-and-payments/",
                "/undergraduate-programs/",
                "/postgraduate-programs/",
            ]
        )

        if (is_nested or has_content_subpath) and path != base_path:
            filtered.append(url)

    # Dedup giữ order
    seen = set()
    unique_filtered: List[str] = []
    for u in filtered:
        if u not in seen:
            seen.add(u)
            unique_filtered.append(u)

    # Sắp xếp ưu tiên đường dẫn dài hơn (nhiều cấp đường dẫn = trang chi tiết sâu hơn)
    unique_filtered.sort(key=lambda u: len(urlparse(u).path.split("/")), reverse=True)
    return unique_filtered


def discover_article_url(base_url: str) -> Optional[str]:
    """Tự động khám phá 01 bài viết/trang chi tiết từ URL gốc (listing page).

    Args:
        base_url: URL trang listing gốc.

    Returns:
        Optional[str]: URL trang chi tiết được tìm thấy, hoặc None nếu không tìm thấy.
    """
    logger.info(f"Đang phân tích trang danh mục để tìm bài chi tiết: {base_url}")
    try:
        headers = {"User-Agent": USER_AGENT}
        res = requests.get(base_url, headers=headers, timeout=10)
        res.raise_for_status()

        candidate_links = extract_candidate_links(res.text, base_url)
        filtered_links = filter_candidate_links(candidate_links, base_url)

        if filtered_links:
            selected_url = filtered_links[0]
            logger.info(f"✓ Đã tự động chọn URL chi tiết: {selected_url} (từ listing {base_url})")
            return selected_url
        else:
            logger.warning(f"⚠ Không tìm thấy URL chi tiết phù hợp trên trang {base_url}")
            return None
    except Exception as e:
        logger.warning(f"⚠ Lỗi khi phân tích liên kết từ {base_url}: {e}")
        return None


def _html_to_clean_markdown(html_text: str) -> tuple[str, str]:
    """Helper trích xuất title và markdown sạch từ raw HTML."""
    soup = BeautifulSoup(html_text, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else "RMIT News & Information"
    title = re.sub(r"\s+", " ", title)

    for elem in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        elem.extract()

    lines = []
    for element in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = element.get_text().strip()
        if not text:
            continue
        tag = element.name
        if tag == "h1":
            lines.append(f"# {text}")
        elif tag == "h2":
            lines.append(f"\n## {text}")
        elif tag == "h3":
            lines.append(f"\n### {text}")
        elif tag == "h4":
            lines.append(f"\n#### {text}")
        elif tag == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)

    markdown_content = "\n\n".join(lines)
    if len(markdown_content) < 100:
        markdown_content = soup.get_text(separator="\n\n")

    return title, markdown_content


async def crawl_article(url: str) -> Optional[Dict[str, str]]:
    """Crawl một bài viết/trang chi tiết từ URL và trả về dict chứa thông tin + content markdown.

    Args:
        url: URL bài viết/trang chi tiết cần crawl.

    Returns:
        Optional[Dict[str, str]]: Dict chứa url, title, date_crawled, content_markdown.
    """
    logger.info(f"Đang crawl nội dung trang chi tiết: {url}")
    date_crawled = datetime.now().isoformat()

    # Strategy 1: Crawl4AI AsyncWebCrawler
    try:
        from crawl4ai import AsyncWebCrawler

        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(url=url)
            if result and getattr(result, "success", True):
                markdown_text = getattr(result, "markdown", "") or ""
                metadata = getattr(result, "metadata", {}) or {}
                title = metadata.get("title", "")

                if not title and hasattr(result, "cleaned_html"):
                    title, _ = _html_to_clean_markdown(result.cleaned_html)

                if markdown_text and len(markdown_text) > 100:
                    logger.info(f"✓ Crawled bài chi tiết thành công (Crawl4AI): {url}")
                    return {
                        "url": url,
                        "title": title or "RMIT Detail Page",
                        "date_crawled": date_crawled,
                        "content_markdown": markdown_text,
                    }
    except Exception as e:
        logger.warning(f"Crawl4AI cho {url} gặp lỗi ({e}), chuyển sang fallback HTTP.")

    # Strategy 2: Fallback qua HTTP requests
    try:
        headers = {"User-Agent": USER_AGENT}
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()

        title, markdown_text = _html_to_clean_markdown(res.text)

        logger.info(f"✓ Crawled bài chi tiết thành công (Fallback HTTP): {url}")
        return {
            "url": url,
            "title": title,
            "date_crawled": date_crawled,
            "content_markdown": markdown_text,
        }

    except requests.HTTPError as http_err:
        status_code = http_err.response.status_code if http_err.response is not None else "Unknown"
        logger.error(f"❌ HTTP Error {status_code} cho URL {url}. Tiếp tục URL tiếp theo.")
        return None
    except Exception as err:
        logger.error(f"❌ Lỗi khi crawl {url}: {err}. Tiếp tục URL tiếp theo.")
        return None


async def crawl_all() -> List[Path]:
    """Crawl toàn bộ các trang chi tiết được tự động khám phá từ ROOT_LISTING_URLS."""
    setup_directory()

    saved_filepaths: List[Path] = []
    file_counter = 1

    for i, root_url in enumerate(ROOT_LISTING_URLS, 1):
        print(f"\n[{i}/{len(ROOT_LISTING_URLS)}] Phân tích trang danh mục: {root_url}")
        logger.info(f"[{i}/{len(ROOT_LISTING_URLS)}] Phân tích trang danh mục: {root_url}")

        # Bước 1: Tự động chọn 01 trang chi tiết từ root_url
        detail_url = discover_article_url(root_url)

        if not detail_url:
            logger.warning(f"Bỏ qua trang listing {root_url} do không tìm thấy bài chi tiết.")
            continue

        # Bước 2: Crawl nội dung trang chi tiết đó
        article = await crawl_article(detail_url)

        if article is None:
            logger.warning(f"Bỏ qua URL lỗi: {detail_url}")
            continue

        filename = f"article_{file_counter:02d}.json"
        filepath = DATA_DIR / filename
        filepath.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")

        msg_saved = f"  ✓ Saved detail article: {filepath} (Source: {detail_url})"
        logger.info(msg_saved)
        print(msg_saved)

        saved_filepaths.append(filepath)
        file_counter += 1

    logger.info(f"Hoàn thành crawl {len(saved_filepaths)} bài chi tiết.")
    return saved_filepaths


if __name__ == "__main__":
    asyncio.run(crawl_all())
