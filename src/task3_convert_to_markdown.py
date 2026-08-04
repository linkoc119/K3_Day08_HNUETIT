"""
Task 3 — Convert toàn bộ dữ liệu trong data/landing/ sang định dạng Markdown.

Sử dụng thư viện MarkItDown của Microsoft để chuyển đổi toàn bộ tài liệu (PDF, DOCX, HTML, JSON, MD)
từ data/landing/ và lưu vào data/standardized/, giữ nguyên cấu trúc thư mục con.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

try:
    from markitdown import MarkItDown
except ImportError:
    MarkItDown = None

# Paths
BASE_DIR = Path(__file__).parent.parent
LANDING_DIR = BASE_DIR / "data" / "landing"
OUTPUT_DIR = BASE_DIR / "data" / "standardized"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

# Configure logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("task3_convert_markdown")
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


def setup_output_directory(output_dir: Path = OUTPUT_DIR) -> None:
    """Tạo thư mục data/standardized/ và thư mục log nếu chưa tồn tại.

    Args:
        output_dir: Đường dẫn tới thư mục lưu trữ kết quả đầu ra.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Thư mục đầu ra đã sẵn sàng: {output_dir}")


def convert_pdf(filepath: Path, md_converter: Any) -> Tuple[bool, str]:
    """Chuyển đổi file PDF sang Markdown bằng MarkItDown.

    Args:
        filepath: Đường dẫn tới file PDF.
        md_converter: Khung chuyển đổi MarkItDown.

    Returns:
        Tuple[bool, str]: (Thành công hay không, Nội dung markdown).
    """
    try:
        result = md_converter.convert(str(filepath))
        return True, result.text_content
    except Exception as e:
        err_msg = str(e)
        if "MissingDependencyException" in err_msg or "[pdf]" in err_msg.lower() or "pdfconverter" in err_msg.lower():
            instructions = 'Thiếu dependency để convert PDF. Hãy cài đặt: pip install "markitdown[pdf]"'
            logger.error(instructions)
            print(f"⚠ {instructions}")
        else:
            logger.error(f"Lỗi khi convert PDF {filepath.name}: {e}")
        return False, ""


def convert_docx(filepath: Path, md_converter: Any) -> Tuple[bool, str]:
    """Chuyển đổi file DOCX sang Markdown bằng MarkItDown.

    Args:
        filepath: Đường dẫn tới file DOCX.
        md_converter: Khung chuyển đổi MarkItDown.

    Returns:
        Tuple[bool, str]: (Thành công hay không, Nội dung markdown).
    """
    try:
        result = md_converter.convert(str(filepath))
        return True, result.text_content
    except Exception as e:
        logger.error(f"Lỗi khi convert DOCX {filepath.name}: {e}")
        return False, ""


def convert_html(filepath: Path, md_converter: Any) -> Tuple[bool, str]:
    """Chuyển đổi file HTML sang Markdown bằng MarkItDown.

    Args:
        filepath: Đường dẫn tới file HTML.
        md_converter: Khung chuyển đổi MarkItDown.

    Returns:
        Tuple[bool, str]: (Thành công hay không, Nội dung markdown).
    """
    try:
        result = md_converter.convert(str(filepath))
        return True, result.text_content
    except Exception as e:
        logger.error(f"Lỗi khi convert HTML {filepath.name}: {e}")
        return False, ""


def convert_json(filepath: Path) -> Tuple[bool, str]:
    """Đọc dữ liệu từ file JSON bài báo (Task 2) và format thành Markdown chuẩn RAG.

    Format output:
    # {title}

    **Source:** {url}

    **Date Crawled:** {date_crawled}

    ---

    {content_markdown}

    Args:
        filepath: Đường dẫn tới file JSON.

    Returns:
        Tuple[bool, str]: (Thành công hay không, Nội dung markdown đã format).
    """
    try:
        content = filepath.read_text(encoding="utf-8")
        data = json.loads(content)

        title = data.get("title") or "Unknown"
        url = data.get("url") or "Unknown"
        date_crawled = data.get("date_crawled") or "Unknown"
        content_md = data.get("content_markdown") or ""

        markdown_text = (
            f"# {title}\n\n"
            f"**Source:** {url}\n\n"
            f"**Date Crawled:** {date_crawled}\n\n"
            f"---\n\n"
            f"{content_md}"
        )
        return True, markdown_text
    except Exception as e:
        logger.error(f"Lỗi khi đọc/format JSON {filepath.name}: {e}")
        return False, ""


def copy_markdown(filepath: Path) -> Tuple[bool, str]:
    """Đọc trực tiếp file đã ở định dạng .md để sao chép sang data/standardized/.

    Args:
        filepath: Đường dẫn tới file .md.

    Returns:
        Tuple[bool, str]: (Thành công hay không, Nội dung file markdown).
    """
    try:
        content = filepath.read_text(encoding="utf-8")
        return True, content
    except Exception as e:
        logger.error(f"Lỗi khi đọc file Markdown {filepath.name}: {e}")
        return False, ""


def convert_file(
    filepath: Path,
    base_landing_dir: Path,
    base_output_dir: Path,
    md_converter: Any,
    stats: Dict[str, int],
) -> bool:
    """Chuyển đổi một file duy nhất và lưu vào thư mục đầu ra tương ứng.

    Args:
        filepath: Đường dẫn tới file cần chuyển đổi.
        base_landing_dir: Thư mục gốc landing.
        base_output_dir: Thư mục gốc standardized.
        md_converter: Đối tượng MarkItDown.
        stats: Dictionary chứa số liệu thống kê kết quả.

    Returns:
        bool: True nếu chuyển đổi thành công.
    """
    # Giữ nguyên cấu trúc thư mục con
    rel_path = filepath.relative_to(base_landing_dir)
    target_path = base_output_dir / rel_path.with_suffix(".md")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    ext = filepath.suffix.lower()

    try:
        if ext == ".pdf":
            success, content = convert_pdf(filepath, md_converter)
            if success:
                target_path.write_text(content, encoding="utf-8")
                msg = f"✓ Converted PDF: {filepath.name} -> {target_path.name}"
                logger.info(msg)
                print(msg)
                stats["PDF converted"] += 1
                return True
            else:
                msg = f"✗ Failed: {filepath.name}"
                logger.error(msg)
                print(msg)
                stats["Failed"] += 1
                return False

        elif ext == ".docx":
            success, content = convert_docx(filepath, md_converter)
            if success:
                target_path.write_text(content, encoding="utf-8")
                msg = f"✓ Converted DOCX: {filepath.name} -> {target_path.name}"
                logger.info(msg)
                print(msg)
                stats["DOCX converted"] += 1
                return True
            else:
                msg = f"✗ Failed: {filepath.name}"
                logger.error(msg)
                print(msg)
                stats["Failed"] += 1
                return False

        elif ext == ".doc":
            # Thử convert bằng MarkItDown, nếu không hỗ trợ ghi log warning và bỏ qua
            try:
                success, content = convert_docx(filepath, md_converter)
                if success:
                    target_path.write_text(content, encoding="utf-8")
                    msg = f"✓ Converted DOC: {filepath.name}"
                    logger.info(msg)
                    print(msg)
                    stats["DOCX converted"] += 1
                    return True
            except Exception:
                pass

            msg = f"⚠ Unsupported file (.doc): {filepath.name}"
            logger.warning(msg)
            print(msg)
            stats["Skipped"] += 1
            return False

        elif ext in (".html", ".htm"):
            success, content = convert_html(filepath, md_converter)
            if success:
                target_path.write_text(content, encoding="utf-8")
                msg = f"✓ Converted HTML: {filepath.name} -> {target_path.name}"
                logger.info(msg)
                print(msg)
                stats["HTML converted"] += 1
                return True
            else:
                msg = f"✗ Failed: {filepath.name}"
                logger.error(msg)
                print(msg)
                stats["Failed"] += 1
                return False

        elif ext == ".json":
            success, content = convert_json(filepath)
            if success:
                target_path.write_text(content, encoding="utf-8")
                msg = f"✓ Converted JSON: {filepath.name} -> {target_path.name}"
                logger.info(msg)
                print(msg)
                stats["JSON converted"] += 1
                return True
            else:
                msg = f"✗ Failed: {filepath.name}"
                logger.error(msg)
                print(msg)
                stats["Failed"] += 1
                return False

        elif ext == ".md":
            # Nếu đã ở dạng markdown, sao chép sang thư mục standardized
            target_path_md = base_output_dir / rel_path
            target_path_md.parent.mkdir(parents=True, exist_ok=True)
            success, content = copy_markdown(filepath)
            if success:
                target_path_md.write_text(content, encoding="utf-8")
                msg = f"✓ Copied Markdown: {filepath.name}"
                logger.info(msg)
                print(msg)
                stats["Markdown copied"] += 1
                return True
            else:
                msg = f"✗ Failed: {filepath.name}"
                logger.error(msg)
                print(msg)
                stats["Failed"] += 1
                return False

        else:
            msg = f"⚠ Unsupported file: {filepath.name}"
            logger.warning(msg)
            print(msg)
            stats["Skipped"] += 1
            return False

    except Exception as e:
        msg = f"✗ Failed: {filepath.name} ({e})"
        logger.error(msg)
        print(msg)
        stats["Failed"] += 1
        return False


def convert_all(landing_dir: Path = LANDING_DIR, output_dir: Path = OUTPUT_DIR) -> Dict[str, int]:
    """Duyệt đệ quy toàn bộ thư mục data/landing/ và convert sang Markdown trong data/standardized/.

    Args:
        landing_dir: Thư mục nguồn chứa tài liệu raw.
        output_dir: Thư mục đích lưu trữ markdown đã chuẩn hóa.

    Returns:
        Dict[str, int]: Thống kê số lượng file xử lý thành công theo từng loại.
    """
    setup_output_directory(output_dir)

    stats: Dict[str, int] = {
        "PDF converted": 0,
        "DOCX converted": 0,
        "HTML converted": 0,
        "JSON converted": 0,
        "Markdown copied": 0,
        "Skipped": 0,
        "Failed": 0,
    }

    if MarkItDown is None:
        logger.error("Chưa cài đặt thư viện markitdown. Hãy chạy: pip install 'markitdown[pdf]'")
        return stats

    md_converter = MarkItDown()

    if not landing_dir.exists():
        logger.warning(f"Thư mục nguồn không tồn tại: {landing_dir}")
        return stats

    # Duyệt đệ quy toàn bộ các file trong landing_dir
    files_to_process = [f for f in landing_dir.rglob("*") if f.is_file() and not f.name.startswith(".")]

    logger.info(f"Tìm thấy {len(files_to_process)} tệp cần xử lý trong {landing_dir}")

    for filepath in files_to_process:
        convert_file(filepath, landing_dir, output_dir, md_converter, stats)

    # In bảng thống kê tổng kết
    summary_lines = [
        "",
        "========== SUMMARY ==========",
        "",
        f"PDF converted: {stats['PDF converted']}",
        f"DOCX converted: {stats['DOCX converted']}",
        f"HTML converted: {stats['HTML converted']}",
        f"JSON converted: {stats['JSON converted']}",
        f"Markdown copied: {stats['Markdown copied']}",
        f"Skipped: {stats['Skipped']}",
        f"Failed: {stats['Failed']}",
        "",
    ]
    summary_text = "\n".join(summary_lines)
    logger.info(summary_text)
    print(summary_text)

    return stats


def main() -> None:
    """Hàm chạy chính của chương trình Task 3."""
    setup_output_directory()
    convert_all()


if __name__ == "__main__":
    main()
