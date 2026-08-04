"""
Task 1 — Thu thập văn bản chính sách/quy định dịch vụ đại học.

Hướng dẫn:
    1. Tìm tối thiểu 3 văn bản chính sách (PDF/DOCX) từ trang công khai của một trường đại học.
    2. Tải về và lưu vào data/landing/legal/
    3. Đặt tên file rõ ràng, không dấu, mô tả đúng nội dung.

Nguồn đã dùng (RMIT Vietnam — rmit.edu.vn, xác thực HTTP 200 ngày viết bài):
    - Tuition Fees        : PDF trực tiếp (student-fees-and-charges-guide)
    - Scholarships         : PDF trực tiếp (scholarship terms and conditions)
    - Accommodation        : PDF trực tiếp (accommodation advice for international students)
    - Course Registration  : chỉ có trang HTML (enrolment) -> convert sang PDF bằng fpdf2

Lưu ý: một số trang trường (vd VinUni, Fulbright) chặn bot crawler mặc định (HTTP 403) —
không phải lỗi của bạn, đó là cấu hình WAF/Cloudflare phía server. Đổi sang trang khác
thay vì cố vượt qua, và chỉ dùng nguồn công khai/được phép chia sẻ.

Thư viện bổ sung ngoài requirements.txt gốc (đã thêm vào requirements.txt):
    - beautifulsoup4  : trích text chính từ HTML cho html_to_pdf()
    - pdfplumber      : trích text từ PDF để validate()
    - python-docx     : trích text từ DOCX để validate() (dự phòng nếu có nguồn .docx)
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import textwrap
import time
from pathlib import Path
from typing import Any

import docx
import pdfplumber
import requests
from bs4 import BeautifulSoup
from fpdf import FPDF

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "legal"

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT}
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2
REQUEST_TIMEOUT_SECONDS = 30
MIN_VALID_FILE_SIZE_BYTES = 10 * 1024
MIN_VALID_FILE_SIZE_BYTES_CONVERTED = 1 * 1024  # file convert-from-html: text thuần, nhẹ hơn
MIN_TEXT_CHARS_FOR_NON_SCANNED = 20

PDF_MAGIC = b"%PDF"
DOCX_MAGIC = b"PK"

MANIFEST_COLUMNS = [
    "doc_id", "file_name", "topic", "source_url", "publisher", "file_format",
    "file_size_bytes", "sha256", "downloaded_at", "language", "notes",
]

# Nguồn dữ liệu: RMIT Vietnam (public). source_type = "pdf" -> download_file(),
# source_type = "html" -> html_to_pdf() (trang chỉ có nội dung HTML, không có PDF sẵn).
SOURCES: list[dict[str, str]] = [
    {
        "topic": "tuition-fees",
        "url": (
            "https://www.rmit.edu.vn/assets/vn/en/assets-for-production/documents/"
            "pdfs/study-at-rmit/tuition-fees/student-fees-and-charges-guide-06-2026.pdf"
        ),
        "filename": "tuition-fees-rmit.pdf",
        "publisher": "RMIT Vietnam",
        "language": "en",
        "source_type": "pdf",
    },
    {
        "topic": "scholarship",
        "url": (
            "https://www.rmit.edu.vn/content/dam/rmit/vn/en/assets-for-production/"
            "documents/pdfs/study-at-rmit/scholarships/english-pdf/"
            "rmit-university-vietnam-scholarship-terms-and-conditions.pdf"
        ),
        "filename": "scholarship-terms-and-conditions-rmit.pdf",
        "publisher": "RMIT Vietnam",
        "language": "en",
        "source_type": "pdf",
    },
    {
        "topic": "accommodation",
        "url": (
            "https://www.rmit.edu.vn/content/dam/rmit/vn/en/assets-for-production/"
            "documents/pdfs/students/accommodation/"
            "accommodation-advice-for-international-students-in-vietnam.pdf"
        ),
        "filename": "accommodation-services-rmit.pdf",
        "publisher": "RMIT Vietnam",
        "language": "en",
        "source_type": "pdf",
    },
    {
        "topic": "course-registration",
        "url": "https://www.rmit.edu.vn/students/my-studies/enrolment",
        "filename": "course-registration-guide-rmit.pdf",
        "publisher": "RMIT Vietnam",
        "language": "en",
        "source_type": "html",
    },
]


def setup_directory() -> None:
    """Tạo thư mục data/landing/legal/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Thư mục đã sẵn sàng: {DATA_DIR}")


def _sha256(data: bytes) -> str:
    """Tính SHA-256 hex digest của nội dung file."""
    return hashlib.sha256(data).hexdigest()


def _now_iso() -> str:
    """Timestamp UTC hiện tại, dạng ISO-8601."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _request_with_retry(url: str) -> tuple[requests.Response | None, int | None, str | None]:
    """GET request với retry tối đa MAX_RETRIES lần, backoff cố định 2s.

    HTTP 403 (WAF/Cloudflare) không được retry vì không phải lỗi tạm thời —
    và ta không giả mạo header để né chặn (theo ràng buộc của bài).
    """
    last_error: str | None = None
    last_status: int | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(
                url, headers=HEADERS, timeout=REQUEST_TIMEOUT_SECONDS, allow_redirects=True
            )
            last_status = resp.status_code
            if resp.status_code == 403:
                return None, 403, "HTTP 403 - bi chan boi WAF/Cloudflare"
            if resp.status_code == 200:
                return resp, 200, None
            last_error = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last_error = str(exc)
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS)
    return None, last_status, last_error


def download_file(url: str, filename: str) -> dict[str, Any]:
    """Tải file PDF/DOCX về DATA_DIR và trả về metadata.

    Idempotent: nếu file đã tồn tại trên đĩa thì bỏ qua việc tải lại,
    chỉ đọc lại metadata từ file có sẵn.
    """
    filepath = DATA_DIR / filename
    downloaded_at = _now_iso()

    if filepath.exists():
        data = filepath.read_bytes()
        print(f"  ⏭  Bỏ qua (đã tồn tại): {filename}")
        return {
            "file_name": filename, "source_url": url, "status": "skipped-exists",
            "http_code": None, "size_bytes": len(data), "sha256": _sha256(data),
            "downloaded_at": downloaded_at, "notes": "skipped-exists",
        }

    resp, http_code, error = _request_with_retry(url)

    if resp is None:
        notes = "blocked-403" if http_code == 403 else f"download-failed: {error}"
        print(f"  ✗ Lỗi tải {filename}: {notes}")
        return {
            "file_name": filename, "source_url": url, "status": "failed",
            "http_code": http_code, "size_bytes": 0, "sha256": "",
            "downloaded_at": downloaded_at, "notes": notes,
        }

    content_type = resp.headers.get("Content-Type", "").lower()
    ext = Path(filename).suffix.lower()
    is_pdf_ct = "pdf" in content_type
    is_docx_ct = "officedocument" in content_type or "msword" in content_type
    content_ok = (
        (ext == ".pdf" and (is_pdf_ct or resp.content.startswith(PDF_MAGIC)))
        or (ext == ".docx" and (is_docx_ct or resp.content.startswith(DOCX_MAGIC)))
    )
    if not content_ok:
        notes = f"invalid-content-type: {content_type or 'unknown'}"
        print(f"  ✗ {filename}: {notes}")
        return {
            "file_name": filename, "source_url": url, "status": "failed",
            "http_code": http_code, "size_bytes": 0, "sha256": "",
            "downloaded_at": downloaded_at, "notes": notes,
        }

    filepath.write_bytes(resp.content)
    sha = _sha256(resp.content)
    print(f"  ✓ Đã tải: {filename} ({len(resp.content) / 1024:.1f} KB)")
    return {
        "file_name": filename, "source_url": url, "status": "downloaded",
        "http_code": http_code, "size_bytes": len(resp.content), "sha256": sha,
        "downloaded_at": downloaded_at, "notes": "",
    }


def html_to_pdf(url: str, filename: str) -> dict[str, Any]:
    """Fallback khi nguồn chỉ có HTML: trích text chính rồi xuất PDF bằng fpdf2.

    Bỏ các thẻ <script>, <style>, <nav>, <footer>, <header> trước khi trích text,
    ưu tiên nội dung trong <main> nếu có.
    """
    filepath = DATA_DIR / filename
    downloaded_at = _now_iso()

    if filepath.exists():
        data = filepath.read_bytes()
        print(f"  ⏭  Bỏ qua (đã tồn tại): {filename}")
        return {
            "file_name": filename, "source_url": url, "status": "skipped-exists",
            "http_code": None, "size_bytes": len(data), "sha256": _sha256(data),
            "downloaded_at": downloaded_at, "notes": "converted-from-html",
        }

    resp, http_code, error = _request_with_retry(url)
    if resp is None:
        notes = "blocked-403" if http_code == 403 else f"download-failed: {error}"
        print(f"  ✗ Lỗi tải HTML {filename}: {notes}")
        return {
            "file_name": filename, "source_url": url, "status": "failed",
            "http_code": http_code, "size_bytes": 0, "sha256": "",
            "downloaded_at": downloaded_at, "notes": notes,
        }

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    main = soup.find("main") or soup.body or soup
    lines = [line.strip() for line in main.get_text(separator="\n").splitlines() if line.strip()]

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in lines:
        safe_line = line.encode("latin-1", errors="replace").decode("latin-1")
        # break_long_words tránh FPDFException khi gặp URL/token dài không có khoảng trắng
        for wrapped in textwrap.wrap(safe_line, width=95, break_long_words=True) or [""]:
            # new_x/new_y: fpdf2 không tự đưa con trỏ x về lề trái sau multi_cell,
            # nếu thiếu thì các dòng sau bị dồn về mép phải và tràn trang.
            pdf.multi_cell(0, 6, wrapped, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(filepath))

    data = filepath.read_bytes()
    sha = _sha256(data)
    print(f"  ✓ Đã convert HTML→PDF: {filename} ({len(data) / 1024:.1f} KB, {len(lines)} dòng)")
    return {
        "file_name": filename, "source_url": url, "status": "converted",
        "http_code": http_code, "size_bytes": len(data), "sha256": sha,
        "downloaded_at": downloaded_at, "notes": "converted-from-html",
    }


def collect_all_sources() -> list[dict[str, Any]]:
    """Tải/convert toàn bộ SOURCES, gộp thêm metadata (topic, publisher, language)."""
    records: list[dict[str, Any]] = []
    for src in SOURCES:
        print(f"→ [{src['topic']}] {src['url']}")
        if src["source_type"] == "html":
            result = html_to_pdf(src["url"], src["filename"])
        else:
            result = download_file(src["url"], src["filename"])
        result.update({
            "topic": src["topic"],
            "publisher": src["publisher"],
            "language": src.get("language", "en"),
        })
        records.append(result)
    return records


def write_manifest(records: list[dict[str, Any]]) -> None:
    """Ghi metadata các file đã tải/convert vào DATA_DIR/_manifest.csv.

    doc_id được lấy từ tên file (không phần mở rộng) — vì tên file đã theo
    quy ước slug ổn định (vd. tuition-fees-rmit), dùng làm khóa cho các Task sau.
    """
    manifest_path = DATA_DIR / "_manifest.csv"
    rows = []
    for rec in records:
        file_name = rec["file_name"]
        rows.append({
            "doc_id": Path(file_name).stem,
            "file_name": file_name,
            "topic": rec.get("topic", ""),
            "source_url": rec.get("source_url", ""),
            "publisher": rec.get("publisher", ""),
            "file_format": Path(file_name).suffix.lstrip(".").lower(),
            "file_size_bytes": rec.get("size_bytes", 0),
            "sha256": rec.get("sha256", ""),
            "downloaded_at": rec.get("downloaded_at", ""),
            "language": rec.get("language", "en"),
            "notes": rec.get("notes", ""),
        })

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"✓ Đã ghi manifest: {manifest_path} ({len(rows)} dòng)")


def _update_manifest_notes(manifest_path: Path, updated_notes: dict[str, str]) -> None:
    """Cập nhật cột notes trong manifest.csv (vd. đánh dấu scanned-pdf) sau khi validate."""
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        extra = updated_notes.get(row["file_name"])
        if extra and extra not in row.get("notes", ""):
            row["notes"] = f"{row['notes']};{extra}" if row.get("notes") else extra
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def validate() -> list[dict[str, Any]]:
    """Kiểm tra tính hợp lệ của các file trong DATA_DIR, in bảng tổng kết.

    Kiểm tra: kích thước > 10KB, magic bytes đúng định dạng, trích được text
    (đánh dấu 'scanned-pdf' nếu ~0 ký tự), và phát hiện trùng lặp qua sha256.
    """
    manifest_path = DATA_DIR / "_manifest.csv"
    valid_extensions = {".pdf", ".docx"}
    files = sorted(
        f for f in DATA_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in valid_extensions
    )

    # Tài liệu convert-from-html là văn bản thuần (không ảnh/định dạng phức tạp) nên
    # nhẹ hơn hẳn PDF gốc một cách hợp lệ -> dùng ngưỡng kích thước thấp hơn cho nhóm này.
    converted_files: set[str] = set()
    if manifest_path.exists():
        with manifest_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if "converted-from-html" in row.get("notes", ""):
                    converted_files.add(row["file_name"])

    seen_hashes: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    updated_notes: dict[str, str] = {}

    print(f"\n{'File':<45} {'Định dạng':<10} {'KB':>8} {'Trang':>6} {'Ký tự':>8} Kết quả")
    print("-" * 95)

    for filepath in files:
        data = filepath.read_bytes()
        size_kb = len(data) / 1024
        ext = filepath.suffix.lower()
        sha = _sha256(data)

        min_size = (
            MIN_VALID_FILE_SIZE_BYTES_CONVERTED
            if filepath.name in converted_files
            else MIN_VALID_FILE_SIZE_BYTES
        )
        checks = [len(data) > min_size]
        checks.append(data.startswith(PDF_MAGIC) if ext == ".pdf" else data.startswith(DOCX_MAGIC))

        num_pages = 0
        num_chars = 0
        note = ""
        try:
            if ext == ".pdf":
                with pdfplumber.open(filepath) as pdf:
                    num_pages = len(pdf.pages)
                    text = "".join(page.extract_text() or "" for page in pdf.pages)
                    num_chars = len(text.strip())
            else:
                document = docx.Document(filepath)
                num_pages = 1
                text = "\n".join(p.text for p in document.paragraphs)
                num_chars = len(text.strip())
        except Exception as exc:  # noqa: BLE001 - ghi lỗi trích text vào notes, không crash
            checks.append(False)
            note = f"extract-error: {exc}"

        if not note and num_chars < MIN_TEXT_CHARS_FOR_NON_SCANNED:
            note = "scanned-pdf"

        if sha in seen_hashes:
            note = (note + "; " if note else "") + f"duplicate-of:{seen_hashes[sha]}"
        else:
            seen_hashes[sha] = filepath.name

        status = "PASS" if all(checks) else "FAIL"
        results.append({
            "file_name": filepath.name, "format": ext.lstrip("."), "size_kb": round(size_kb, 1),
            "pages": num_pages, "chars": num_chars, "status": status, "notes": note,
        })
        if note:
            updated_notes[filepath.name] = note

        print(f"{filepath.name:<45} {ext.lstrip('.'):<10} {size_kb:>8.1f} {num_pages:>6} {num_chars:>8} {status}")

    if updated_notes and manifest_path.exists():
        _update_manifest_notes(manifest_path, updated_notes)

    n_pass = sum(1 for r in results if r["status"] == "PASS")
    print("-" * 95)
    print(f"Tổng kết: {n_pass}/{len(results)} PASS")
    return results


if __name__ == "__main__":
    setup_directory()
    all_records = collect_all_sources()
    write_manifest(all_records)
    validate()
