"""
Task 1 — Thu thập văn bản chính sách/quy định dịch vụ đại học.

Module thu thập các văn bản quy định, chính sách đại học (PDF, DOCX) 
từ website công khai của trường đại học (RMIT Vietnam) và lưu vào
thư mục data/landing/legal/.

Quy trình 2 bước:
1. Từ URL gốc (listing page), khám phá liên kết (candidate links) để chọn 01 URL trang chi tiết hoặc PDF trực tiếp.
2. Tải file PDF trực tiếp hoặc convert nội dung HTML chi tiết thành PDF bằng fpdf2.
"""

import logging
import sys
from pathlib import Path
from typing import List, Optional
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup
from fpdf import FPDF

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "landing" / "legal"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Configure logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("task1_legal_docs")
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
    """Tạo thư mục data/landing/legal/ và logs/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    msg = f"✓ Thư mục đã sẵn sàng: {DATA_DIR}"
    logger.info(msg)
    print(msg)


def extract_candidate_links(html: str, base_url: str) -> List[str]:
    """Trích xuất toàn bộ liên kết từ HTML của trang listing.

    Args:
        html: Nội dung HTML của trang listing.
        base_url: URL gốc để resolve relative links.

    Returns:
        List[str]: Danh sách tất cả các URL tìm thấy.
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
    """Lọc danh sách liên kết để chọn các trang nội dung chi tiết hoặc file PDF.

    Args:
        candidate_links: Danh sách tất cả liên kết trích xuất từ trang listing.
        base_url: URL gốc của trang listing.

    Returns:
        List[str]: Danh sách các liên kết trang chi tiết phù hợp đã được sắp xếp ưu tiên.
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

        # Bỏ qua file tĩnh không dùng
        if any(path.lower().endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".gif", ".css", ".js", ".ico", ".svg"]):
            continue

        # Nếu là file PDF trực tiếp -> ưu tiên hàng đầu
        if path.lower().endswith(".pdf") or path.lower().endswith(".docx"):
            filtered.append(url)
            continue

        if path in generic_pages:
            continue

        is_nested = base_path and path.startswith(base_path + "/")
        has_content_subpath = any(
            sub in path
            for sub in [
                "/tuition-fees/",
                "/scholarships/",
                "/students/",
                "/library/",
                "/fees-and-payments/",
                "/undergraduate-programs/",
            ]
        )

        if (is_nested or has_content_subpath) and path != base_path:
            filtered.append(url)

    # Loại bỏ trùng lặp giữ thứ tự
    seen = set()
    unique_filtered: List[str] = []
    for u in filtered:
        if u not in seen:
            seen.add(u)
            unique_filtered.append(u)

    # Ưu tiên PDF lên đầu, sau đó đến URL có đường dẫn sâu hơn
    unique_filtered.sort(
        key=lambda u: (1 if u.lower().endswith(".pdf") or u.lower().endswith(".docx") else 0, len(urlparse(u).path.split("/"))),
        reverse=True,
    )
    return unique_filtered


def discover_detail_url(base_url: str, default_pdf: Optional[str] = None) -> Optional[str]:
    """Tự động khám phá URL bài viết/trang chi tiết hoặc PDF từ trang listing gốc.

    Args:
        base_url: URL gốc (listing page).
        default_pdf: PDF mặc định dự phòng nếu có.

    Returns:
        Optional[str]: URL trang chi tiết hoặc PDF được chọn, hoặc None.
    """
    try:
        headers = {"User-Agent": USER_AGENT}
        res = requests.get(base_url, headers=headers, timeout=10)
        res.raise_for_status()

        candidates = extract_candidate_links(res.text, base_url)
        filtered = filter_candidate_links(candidates, base_url)

        if filtered:
            discovered = filtered[0]
            logger.info(f"✓ Discovered detail URL từ {base_url} -> {discovered}")
            return discovered
    except Exception as e:
        logger.warning(f"Không thể khám phá liên kết từ {base_url}: {e}")

    if default_pdf:
        logger.info(f"Sử dụng fallback PDF cho {base_url}: {default_pdf}")
        return default_pdf
    return None


def download_file(url: str, filename: str, timeout: int = 15) -> bool:
    """Tải trực tiếp file (PDF/DOCX) từ URL bằng requests."""
    filepath = DATA_DIR / filename
    try:
        headers = {"User-Agent": USER_AGENT}
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()

        if len(response.content) < 1024:
            logger.warning(f"File {filename} quá nhỏ ({len(response.content)} bytes).")
            return False

        filepath.write_bytes(response.content)
        msg_dl = f"✓ Downloaded {filename}"
        msg_save = f"✓ Saved {filepath}"
        logger.info(msg_dl)
        logger.info(msg_save)
        print(msg_dl)
        print(msg_save)
        return True
    except Exception as e:
        logger.error(f"Lỗi khi tải file {url}: {e}")
        return False


def save_html_as_pdf(text_or_html: str, filename: str) -> Optional[Path]:
    """Chuyển đổi nội dung HTML/text thành PDF bằng fpdf2 và lưu file."""
    filepath = DATA_DIR / filename
    try:
        if "<html" in text_or_html.lower() or "<div" in text_or_html.lower() or "<p>" in text_or_html.lower():
            soup = BeautifulSoup(text_or_html, "html.parser")
            for elem in soup(["script", "style", "nav", "footer", "header"]):
                elem.extract()
            text_content = soup.get_text(separator="\n")
        else:
            text_content = text_or_html

        text_lines = [line.strip() for line in text_content.splitlines() if line.strip()]
        clean_text = "\n".join(text_lines)

        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font("Helvetica", size=10)

        for line in clean_text.splitlines():
            safe_line = line.encode("latin-1", "replace").decode("latin-1")
            if safe_line.strip():
                pdf.multi_cell(w=0, h=6, text=safe_line[:150])

        pdf.output(str(filepath))

        msg_conv = f"✓ Converted HTML -> PDF ({filename})"
        msg_save = f"✓ Saved {filepath}"
        logger.info(msg_conv)
        logger.info(msg_save)
        print(msg_conv)
        print(msg_save)
        return filepath
    except Exception as e:
        logger.error(f"Lỗi khi chuyển đổi HTML/Text sang PDF {filename}: {e}")
        return None


def fetch_and_convert_html_to_pdf(url: str, filename: str, timeout: int = 15) -> bool:
    """Crawl HTML từ trang chi tiết và chuyển đổi sang PDF."""
    try:
        headers = {"User-Agent": USER_AGENT}
        res = requests.get(url, headers=headers, timeout=timeout)
        res.raise_for_status()
        result = save_html_as_pdf(res.text, filename)
        return result is not None
    except Exception as e:
        logger.error(f"Lỗi khi crawl HTML chi tiết từ {url}: {e}")
        return False


def collect_documents() -> List[Path]:
    """Thu thập tối thiểu 3-4 văn bản chính sách đại học qua quy trình 2 bước khám phá liên kết."""
    setup_directory()

    targets = [
        {
            "name": "tuition-fees-rmit.pdf",
            "root_url": "https://www.rmit.edu.vn/study-at-rmit/tuition-fees",
            "fallback_pdf": "https://www.rmit.edu.vn/assets/vn/en/assets-for-production/documents/pdfs/study-at-rmit/tuition-fees/student-fees-and-charges-guide-06-2026.pdf",
        },
        {
            "name": "fees-and-payments-rmit.pdf",
            "root_url": "https://www.rmit.edu.vn/study-at-rmit/tuition-fees",
            "fallback_pdf": "https://www.rmit.edu.vn/assets/vn/en/assets-for-production/documents/pdfs/study-at-rmit/tuition-fees/student-fees-and-charges-guide-06-2026.pdf",
        },
        {
            "name": "scholarship-rmit.pdf",
            "root_url": "https://www.rmit.edu.vn/study-at-rmit/scholarships",
            "fallback_pdf": "https://www.rmit.edu.vn/content/dam/rmit/vn/en/assets-for-production/documents/pdfs/study-at-rmit/scholarships/english-pdf/rmit-university-vietnam-scholarship-terms-and-conditions.pdf",
        },
        {
            "name": "academic-achievement-scholarship-rmit.pdf",
            "root_url": "https://www.rmit.edu.vn/study-at-rmit/scholarships",
            "fallback_pdf": "https://www.rmit.edu.vn/content/dam/rmit/vn/en/assets-for-production/documents/pdfs/study-at-rmit/scholarships/english-pdf/rmit-university-vietnam-scholarship-terms-and-conditions.pdf",
        },
    ]

    saved_files: List[Path] = []

    for target in targets:
        filename = target["name"]
        root_url = target["root_url"]
        fallback_pdf = target["fallback_pdf"]

        print(f"\n--- Đang thu thập: {filename} ---")
        detail_url = discover_detail_url(root_url, fallback_pdf)

        if not detail_url:
            logger.warning(f"Không tìm thấy detail URL cho {filename}. Bỏ qua.")
            continue

        success = False
        if detail_url.lower().endswith(".pdf") or detail_url.lower().endswith(".docx"):
            success = download_file(detail_url, filename)
        else:
            success = fetch_and_convert_html_to_pdf(detail_url, filename)

        if not success and fallback_pdf:
            success = download_file(fallback_pdf, filename)

        if success:
            saved_files.append(DATA_DIR / filename)

    logger.info(f"Hoàn thành thu thập {len(saved_files)} file văn bản chính sách.")
    return saved_files


if __name__ == "__main__":
    collect_documents()
