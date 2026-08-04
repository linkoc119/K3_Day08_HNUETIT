"""
Task 8 — PageIndex Vectorless RAG.

PageIndex hiểu cấu trúc tài liệu (mục lục, heading, phân cấp section) và điều
hướng bằng LLM thay vì so khớp vector — khác hẳn Task 5 (dense/cosine similarity).
Kết quả Task 8 dùng làm FALLBACK ở Task 9 khi hybrid search (Task 5+6+7) không đủ tốt.

Dùng SDK chính thức `pageindex` (PyPI, có trong requirements.txt) thay vì tự gọi
HTTP thô — SDK bọc đúng base URL/header hiện tại (https://api.pageindex.ai),
tránh đoán sai endpoint. TUY NHIÊN cấu trúc JSON bên trong get_retrieval() (danh
sách node/section kết quả) KHÔNG được document đầy đủ trong SDK — đây là lý do
NGUYÊN TẮC SỐ MỘT của module này: luôn in/log response thật (PAGEINDEX_DEBUG=1)
trước khi viết logic parse, và mọi truy cập dict dùng .get() với fallback thay
vì resp["key"] trực tiếp.

Cài đặt:
    pip install pageindex python-dotenv fpdf2
    Cần font Unicode để render PDF tiếng Việt (fpdf2 mặc định Latin-1, tiếng Việt
    sẽ lỗi). Debian/Ubuntu có sẵn tại /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
    (gói fonts-dejavu-core); nếu không có, cài `sudo apt install fonts-dejavu-core`
    hoặc tải từ https://dejavu-fonts.github.io/ rồi đặt biến môi trường
    DEJAVU_FONT_PATH trỏ tới file .ttf.
"""

from __future__ import annotations

import json
import logging
import os
import re
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from fpdf import FPDF
from pageindex import PageIndexClient

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
DEBUG_RAW = os.getenv("PAGEINDEX_DEBUG", "0") == "1"

PROJECT_ROOT = Path(__file__).parent.parent
STANDARDIZED_DIR = PROJECT_ROOT / "data" / "standardized"
PDF_DIR = PROJECT_ROOT / "data" / "pageindex_pdf"
DOC_REGISTRY = PROJECT_ROOT / "data" / "pageindex_docs.json"
LOG_DIR = PROJECT_ROOT / "logs"

DEJAVU_REGULAR = os.getenv("DEJAVU_FONT_PATH", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
DEJAVU_BOLD = os.getenv("DEJAVU_FONT_BOLD_PATH", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

UPLOAD_POLL_INTERVAL_SECONDS = 3
UPLOAD_POLL_TIMEOUT_SECONDS = 300
QUERY_POLL_INTERVAL_SECONDS = 2
QUERY_POLL_TIMEOUT_SECONDS = 60
MAX_DOCS_PER_QUERY = 5  # giới hạn số document gọi mỗi truy vấn — API nhận 1 doc_id/lần nên tốn quota
RETRY_BACKOFF_SECONDS = [2, 4, 8]

# submit_query()/get_retrieval() gọi HTTP trực tiếp (không qua PageIndexClient)
# vì PageIndexClient bọc mọi lỗi HTTP thành PageIndexAPIError chung, không giữ
# lại status_code — không thể phân biệt 401 (key sai, không nên retry) với
# 429/5xx (nên retry) nếu chỉ bắt exception của SDK. URL/header lấy đúng theo
# PageIndexClient.BASE_URL đã verify hoạt động ở bước upload phía trên.
PAGEINDEX_BASE_URL = "https://api.pageindex.ai"

FRONT_MATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


def _setup_logger() -> logging.Logger:
    """Log song song ra logs/pageindex.log và stdout."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("task8_pageindex")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / "pageindex.log", encoding="utf-8")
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


def _parse_front_matter(content: str) -> tuple[dict[str, str], str]:
    """Tách YAML front matter (định dạng key: "value" do Task 3 sinh ra) khỏi body."""
    match = FRONT_MATTER_RE.match(content)
    if not match:
        return {}, content
    fm_block, body = match.group(1), match.group(2)
    metadata: dict[str, str] = {}
    for line in fm_block.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        metadata[key] = value
    return metadata, body.lstrip("\n")


def _debug_dump(label: str, resp: Any) -> None:
    """In + ghi log response thật — NGUYÊN TẮC SỐ MỘT của module: viết logic parse
    dựa trên schema thật quan sát được, không đoán (API deprecated có thể đã đổi field)."""
    try:
        preview = json.dumps(resp, ensure_ascii=False, indent=2, default=str)
    except TypeError:
        preview = str(resp)

    if DEBUG_RAW:
        print(f"\n[DEBUG_RAW] {label}:\n{preview[:3000]}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    raw_log_path = LOG_DIR / "pageindex_raw_response.json"
    entry = {"label": label, "timestamp": _now_iso(), "response": resp}
    with raw_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def _check_font_files() -> tuple[str, str]:
    """Kiểm tra font Unicode tồn tại, raise lỗi rõ nghĩa kèm hướng dẫn nếu thiếu."""
    if not Path(DEJAVU_REGULAR).exists():
        raise FileNotFoundError(
            f"Không tìm thấy font Unicode tại {DEJAVU_REGULAR}. "
            "Cài bằng `sudo apt install fonts-dejavu-core` (Debian/Ubuntu) hoặc tải "
            "DejaVuSans.ttf từ https://dejavu-fonts.github.io/ rồi đặt biến môi trường "
            "DEJAVU_FONT_PATH trỏ tới file .ttf."
        )
    bold = DEJAVU_BOLD if Path(DEJAVU_BOLD).exists() else DEJAVU_REGULAR
    return DEJAVU_REGULAR, bold


def markdown_to_pdf(md_path: Path) -> Path:
    """
    Convert 1 file .md (có YAML front matter từ Task 3) sang PDF trung gian để
    upload lên PageIndex (API chỉ nhận PDF, không nhận .md trực tiếp).

    - Tách front matter khỏi body TRƯỚC khi render — không để URL/timestamp lọt
      vào nội dung tài liệu; front matter vẫn được đọc riêng ở upload_documents()
      để lưu vào registry (title/source_url/category), không bị mất thông tin.
    - Dùng font DejaVuSans.ttf (Unicode, xem hướng dẫn ở docstring đầu file)
      thay vì font Latin-1 mặc định của fpdf2 — nếu không, tiếng Việt sẽ lỗi.
    - Giữ heading Markdown (#, ##, ...) thành dòng in đậm cỡ chữ lớn hơn theo
      cấp độ — PageIndex xây cây tài liệu dựa vào heading, render phẳng hết
      thành 1 cỡ chữ sẽ làm mất toàn bộ lợi thế cấu trúc của PageIndex.

    Returns:
        Đường dẫn PDF trung gian trong data/pageindex_pdf/ (KHÔNG ghi vào
        data/standardized/ — giữ landing/standardized zone immutable).
    """
    regular_font, bold_font = _check_font_files()

    raw = md_path.read_text(encoding="utf-8")
    _front_matter, body = _parse_front_matter(raw)

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PDF_DIR / f"{md_path.stem}.pdf"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_font("DejaVu", "", regular_font)
    pdf.add_font("DejaVu", "B", bold_font)
    pdf.add_page()

    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            pdf.ln(3)
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.*)", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            size = max(12, 20 - 2 * level)
            pdf.set_font("DejaVu", "B", size)
            text = heading_match.group(2)
        else:
            pdf.set_font("DejaVu", "", 11)
            text = stripped

        # new_x/new_y: fpdf2 không tự đưa con trỏ x về lề trái sau multi_cell,
        # thiếu 2 tham số này thì dòng sau bị dồn về mép phải và tràn trang
        # (lỗi đã gặp và fix ở Task 1 html_to_pdf, áp dụng lại ở đây).
        for wrapped in textwrap.wrap(text, width=95, break_long_words=True) or [""]:
            pdf.multi_cell(0, 6.5, wrapped, new_x="LMARGIN", new_y="NEXT")

        if heading_match:
            pdf.ln(1)

    pdf.output(str(output_path))
    return output_path


def load_doc_registry() -> dict[str, dict[str, Any]]:
    """Đọc registry data/pageindex_docs.json, trả {} nếu chưa tồn tại/lỗi JSON."""
    if not DOC_REGISTRY.exists():
        return {}
    try:
        return json.loads(DOC_REGISTRY.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning(f"⚠ {DOC_REGISTRY} lỗi JSON, coi như rỗng.")
        return {}


def _save_doc_registry(registry: dict[str, dict[str, Any]]) -> None:
    DOC_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    DOC_REGISTRY.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def _poll_upload_ready(client: PageIndexClient, pageindex_doc_id: str) -> str:
    """Poll get_tree() tới khi tài liệu sẵn sàng retrieval hoặc timeout/failed.
    Upload là bất đồng bộ — query ngay sau submit_document() sẽ trả rỗng.

    QUAN TRỌNG (phát hiện khi test với API thật, không phải suy đoán): status
    "completed" (cây tài liệu đã dựng xong) và retrieval_ready=True (đã sẵn
    sàng để submit_query()) là 2 tín hiệu KHÁC NHAU, không đồng bộ — quan sát
    thực tế thấy 1 lần poll trả status="completed" nhưng retrieval_ready vẫn
    False, và chỉ sau đó vài giây poll lại mới thấy retrieval_ready=True. Vì
    vậy PHẢI chờ đúng retrieval_ready=True (giống is_retrieval_ready() của
    SDK), không được coi status="completed" là đủ điều kiện dừng poll.
    """
    deadline = time.time() + UPLOAD_POLL_TIMEOUT_SECONDS
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        try:
            tree_resp = client.get_tree(pageindex_doc_id)
        except Exception as exc:  # noqa: BLE001 - lỗi poll tạm thời, thử lại tới timeout
            logger.warning(f"  ⚠ Lỗi poll get_tree (lần {attempt}): {exc}")
            time.sleep(UPLOAD_POLL_INTERVAL_SECONDS)
            continue

        _debug_dump(f"get_tree({pageindex_doc_id})#{attempt}", tree_resp)
        status = tree_resp.get("status", "")
        if status == "failed":
            return "failed"
        if tree_resp.get("retrieval_ready") is True:
            return "completed"

        logger.info(
            f"  ... status={status or 'processing'} retrieval_ready={tree_resp.get('retrieval_ready')}, "
            f"poll lại sau {UPLOAD_POLL_INTERVAL_SECONDS}s"
        )
        time.sleep(UPLOAD_POLL_INTERVAL_SECONDS)

    logger.warning(f"  ⚠ Timeout {UPLOAD_POLL_TIMEOUT_SECONDS}s chờ xử lý tài liệu {pageindex_doc_id}")
    return "timeout"


def upload_documents(force: bool = False) -> dict[str, dict[str, Any]]:
    """
    Convert toàn bộ data/standardized/**/*.md sang PDF rồi upload lên PageIndex.

    Idempotent: file đã có trong registry với status="completed" thì bỏ qua,
    trừ khi force=True. 1 file lỗi không làm dừng cả batch (try/except riêng).
    """
    if not PAGEINDEX_API_KEY:
        logger.error(
            "✗ Thiếu PAGEINDEX_API_KEY. Đăng ký tại https://pageindex.ai để lấy key, "
            "rồi thêm vào .env: PAGEINDEX_API_KEY=..."
        )
        return {}

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    registry = load_doc_registry()

    md_files = sorted(f for f in STANDARDIZED_DIR.rglob("*.md") if f.name != "_manifest.csv")
    logger.info(f"Tìm thấy {len(md_files)} file .md trong {STANDARDIZED_DIR}")

    for md_path in md_files:
        local_doc_id = md_path.stem
        try:
            existing = registry.get(local_doc_id)
            if not force and existing and existing.get("status") == "completed":
                logger.info(f"  SKIP (đã upload): {md_path.name}")
                continue

            front_matter, _ = _parse_front_matter(md_path.read_text(encoding="utf-8"))
            title = front_matter.get("title", md_path.stem)
            category = front_matter.get("category") or md_path.parent.name
            source_url = front_matter.get("source_url", "")

            logger.info(f"→ Convert + upload: {md_path.name}")
            pdf_path = markdown_to_pdf(md_path)

            submit_resp = client.submit_document(str(pdf_path))
            _debug_dump(f"submit_document({md_path.name})", submit_resp)
            pageindex_doc_id = submit_resp.get("doc_id")
            if not pageindex_doc_id:
                raise RuntimeError(f"submit_document không trả doc_id: {submit_resp}")

            status = _poll_upload_ready(client, pageindex_doc_id)

            registry[local_doc_id] = {
                "pageindex_doc_id": pageindex_doc_id,
                "file_name": md_path.name,
                "title": title,
                "category": category,
                "source_url": source_url,
                "uploaded_at": _now_iso(),
                "status": status,
            }
            _save_doc_registry(registry)
            logger.info(f"  ✓ {md_path.name} -> pageindex_doc_id={pageindex_doc_id} status={status}")

        except Exception as exc:  # noqa: BLE001 - 1 file lỗi không được làm dừng cả batch
            logger.error(f"✗ Lỗi upload {md_path.name}: {exc}")
            registry[local_doc_id] = {
                **registry.get(local_doc_id, {}),
                "file_name": md_path.name,
                "status": "failed",
                "error": str(exc),
                "uploaded_at": _now_iso(),
            }
            _save_doc_registry(registry)

    return registry


_deprecation_warned = False


def _check_deprecation(resp: dict[str, Any], context: str) -> None:
    """In cảnh báo deprecation MỘT LẦN (không spam log mỗi request) — API
    /retrieval đã xác nhận trả field 'deprecation' thật khi test trực tiếp."""
    global _deprecation_warned
    dep = resp.get("deprecation")
    if dep and not _deprecation_warned:
        logger.warning(f"⚠ [DEPRECATED] {context}: {dep.get('message', 'API endpoint đã deprecated.')}")
        _deprecation_warned = True


def _pageindex_request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    """Gọi HTTP trực tiếp tới PageIndex API để giữ được status_code thật, phục
    vụ retry/xử lý lỗi phân biệt theo loại: 401 (key sai) không retry; 429
    (hết quota) và 5xx retry exponential backoff 3 lần (2s/4s/8s)."""
    headers = {"api_key": PAGEINDEX_API_KEY}
    url = f"{PAGEINDEX_BASE_URL}{path}"
    backoffs = RETRY_BACKOFF_SECONDS
    last_error = "unknown"

    for attempt in range(len(backoffs) + 1):
        try:
            resp = requests.request(method, url, headers=headers, timeout=30, **kwargs)
        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt < len(backoffs):
                time.sleep(backoffs[attempt])
            continue

        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 401:
            raise RuntimeError(f"PAGEINDEX_API_KEY không hợp lệ (401 Unauthorized): {resp.text[:200]}")
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            reason = "429 rate limit" if resp.status_code == 429 else f"lỗi server {resp.status_code}"
            last_error = f"{resp.status_code}: {resp.text[:200]}"
            if attempt < len(backoffs):
                logger.warning(f"⚠ {reason}, thử lại sau {backoffs[attempt]}s (lần {attempt + 1}/{len(backoffs)})...")
                time.sleep(backoffs[attempt])
            continue
        # lỗi 4xx khác (400, 404, ...) — không phải lỗi tạm thời, không retry
        raise RuntimeError(f"PageIndex API lỗi {resp.status_code}: {resp.text[:200]}")

    raise RuntimeError(f"PageIndex API lỗi sau {len(backoffs) + 1} lần thử: {last_error}")


def extract_nodes(resp: dict[str, Any]) -> list[dict[str, Any]]:
    """Trích danh sách node kết quả từ response get_retrieval(). Đã XÁC NHẬN
    field thật là 'retrieved_nodes' qua test trực tiếp với API (xem
    logs/pageindex_raw_response.json) — các key còn lại chỉ là fallback phòng
    hờ API đổi tên field trong tương lai (API /retrieval đã deprecated)."""
    for key in ("retrieved_nodes", "nodes", "results", "data"):
        value = resp.get(key)
        if isinstance(value, list):
            return value
    return []


def _flatten_relevant_contents(node: dict[str, Any]) -> list[dict[str, str]]:
    """Làm phẳng relevant_contents[][] (cấu trúc lồng 2 tầng đã xác nhận qua
    test thật: retrieved_nodes[] → relevant_contents[][] → {section_title,
    relevant_content}) thành list phẳng. Duyệt HẾT các node/content — cắt cứng
    ở tầng ngoài (vd chỉ lấy 2 node đầu) sẽ làm mất kết quả tốt nằm ở node sau."""
    flat: list[dict[str, str]] = []
    for group in node.get("relevant_contents") or []:
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, dict):
                continue
            content = item.get("relevant_content", "")
            if content:
                flat.append({
                    "section_title": item.get("section_title") or node.get("title", ""),
                    "relevant_content": content,
                })
    return flat


def _query_one_doc(pageindex_doc_id: str, query: str) -> list[dict[str, Any]]:
    """Submit query cho 1 document, poll get_retrieval tới completed/failed/timeout,
    trả list node thô (chưa gắn metadata registry, chưa tính score). Không raise
    ra ngoài — mọi lỗi trả [] kèm log, để pageindex_search() luôn fail-soft."""
    try:
        submit_resp = _pageindex_request(
            "POST", "/retrieval/", json={"doc_id": pageindex_doc_id, "query": query, "thinking": False}
        )
    except Exception as exc:  # noqa: BLE001 - fail-soft
        logger.error(f"✗ Lỗi submit_query cho {pageindex_doc_id}: {exc}")
        return []

    _debug_dump(f"submit_query({pageindex_doc_id})", submit_resp)
    _check_deprecation(submit_resp, "submit_query")

    retrieval_id = submit_resp.get("retrieval_id")
    if not retrieval_id:
        logger.error(f"✗ submit_query không trả retrieval_id: {submit_resp}")
        return []

    deadline = time.time() + QUERY_POLL_TIMEOUT_SECONDS
    while time.time() < deadline:
        try:
            result = _pageindex_request("GET", f"/retrieval/{retrieval_id}/")
        except Exception as exc:  # noqa: BLE001 - fail-soft
            logger.error(f"✗ Lỗi get_retrieval cho {pageindex_doc_id}: {exc}")
            return []

        status = result.get("status")
        if status == "completed":
            _debug_dump(f"get_retrieval({retrieval_id})", result)
            return extract_nodes(result)
        if status == "failed":
            logger.warning(f"⚠ Truy vấn thất bại cho doc {pageindex_doc_id}: {result.get('error', '')}")
            return []
        time.sleep(QUERY_POLL_INTERVAL_SECONDS)

    logger.warning(f"⚠ Timeout {QUERY_POLL_TIMEOUT_SECONDS}s chờ kết quả truy vấn cho doc {pageindex_doc_id}")
    return []


def pageindex_search(
    query: str,
    top_k: int = 5,
    doc_ids: list[str] | None = None,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """
    Tìm kiếm trên PageIndex — nhánh VECTORLESS, điều hướng bằng LLM dựa trên
    cấu trúc heading/section của tài liệu thay vì so khớp embedding (Task 5).

    API chỉ nhận 1 doc_id/lần submit_query() nên phải lặp qua từng document
    trong registry, gọi song song bằng ThreadPoolExecutor rồi gộp kết quả theo
    kiểu round-robin (lấy lần lượt 1 kết quả/document theo thứ tự cố định
    trong registry, KHÔNG theo thứ tự hoàn thành song song — thứ tự hoàn thành
    không tái lập được giữa các lần chạy). ĐÁNH ĐỔI: cách này chậm hơn hẳn 1
    lần query vector trên toàn corpus (Task 5) và tốn quota theo số document,
    nên giới hạn tối đa MAX_DOCS_PER_QUERY document/truy vấn.

    PageIndex KHÔNG trả score tương đồng thật. score ở đây TỰ GÁN theo thứ
    hạng sau khi gộp (1/(rank+1)), đánh dấu score_type="rank_based_synthetic".
    CẢNH BÁO (cùng bẫy như RRF ở Task 7): score này KHÔNG so sánh được với
    cosine similarity của Task 5 hay rerank_score của Task 7 — Task 9 TUYỆT ĐỐI
    không được dùng score này để quyết định ngưỡng fallback.

    Toàn bộ hàm FAIL-SOFT: không bao giờ raise ra ngoài, luôn trả list (có thể
    rỗng) — Task 9 gọi hàm này như fallback nên không được phép làm sập pipeline.

    Args:
        query: câu truy vấn.
        top_k: số kết quả tối đa, mặc định 5 (không raise khi <=0, chỉ trả rỗng
            hoặc không cắt — khác Task 5/6/7 vì đây là hàm fail-soft tuyệt đối).
        doc_ids: giới hạn tìm trong các local_doc_id/pageindex_doc_id này; None
            = toàn bộ registry.
        category: lọc "legal" | "news" | None.

    Returns:
        List[{'rank', 'content', 'score', 'score_type', 'source': "pageindex",
        'metadata': {doc_id, title, category, source_url, section, pageindex_doc_id}}]
    """
    if not query or not query.strip():
        return []

    if not PAGEINDEX_API_KEY:
        logger.error(
            "✗ Thiếu PAGEINDEX_API_KEY. Đăng ký tại https://pageindex.ai để lấy key, "
            "rồi thêm vào .env: PAGEINDEX_API_KEY=..."
        )
        return []

    try:
        registry = load_doc_registry()
        if not registry:
            logger.warning(
                f"⚠ Registry {DOC_REGISTRY} rỗng/chưa tồn tại — hãy chạy "
                "`python src/task8_pageindex.py --upload` trước."
            )
            return []

        candidates = [
            (local_id, info) for local_id, info in registry.items()
            if info.get("status") == "completed"
            and (doc_ids is None or local_id in doc_ids or info.get("pageindex_doc_id") in doc_ids)
            and (category is None or info.get("category") == category)
        ]
        if not candidates:
            logger.warning("⚠ Không có document nào trong registry khớp bộ lọc (doc_ids/category, status=completed).")
            return []

        if len(candidates) > MAX_DOCS_PER_QUERY:
            logger.info(f"  Giới hạn {MAX_DOCS_PER_QUERY}/{len(candidates)} document để tránh tốn quota.")
            candidates = candidates[:MAX_DOCS_PER_QUERY]

        t0 = time.perf_counter()
        doc_nodes: dict[str, list[dict[str, Any]]] = {}
        with ThreadPoolExecutor(max_workers=len(candidates)) as executor:
            future_to_local_id = {
                executor.submit(_query_one_doc, info["pageindex_doc_id"], query): local_id
                for local_id, info in candidates
            }
            for future in as_completed(future_to_local_id):
                local_id = future_to_local_id[future]
                try:
                    doc_nodes[local_id] = future.result()
                except Exception as exc:  # noqa: BLE001 - fail-soft
                    logger.error(f"✗ Lỗi truy vấn document {local_id}: {exc}")
                    doc_nodes[local_id] = []

        info_by_id = dict(candidates)
        per_doc_items: dict[str, list[dict[str, Any]]] = {}
        for local_id, _info in candidates:
            items = []
            for node in doc_nodes.get(local_id, []):
                for content_item in _flatten_relevant_contents(node):
                    items.append({
                        "content": content_item["relevant_content"],
                        "section": content_item["section_title"],
                        "local_doc_id": local_id,
                    })
            per_doc_items[local_id] = items

        merged: list[dict[str, Any]] = []
        max_len = max((len(v) for v in per_doc_items.values()), default=0)
        for i in range(max_len):
            for local_id, _info in candidates:
                items = per_doc_items.get(local_id, [])
                if i < len(items):
                    merged.append(items[i])

        elapsed_ms = (time.perf_counter() - t0) * 1000

        results = []
        for rank, item in enumerate(merged[:top_k] if top_k > 0 else merged, start=1):
            info = info_by_id[item["local_doc_id"]]
            results.append({
                "rank": rank,
                "content": item["content"],
                "score": round(1.0 / (rank + 1), 4),
                "score_type": "rank_based_synthetic",
                "source": "pageindex",
                "metadata": {
                    "doc_id": item["local_doc_id"],
                    "title": info.get("title", ""),
                    "category": info.get("category", ""),
                    "source_url": info.get("source_url", ""),
                    "section": item["section"],
                    "pageindex_doc_id": info.get("pageindex_doc_id", ""),
                },
            })

        logger.info(
            f'Query: "{query[:60]}" | {len(candidates)} document truy vấn | '
            f"{len(merged)} item thu được → {len(results)} kết quả | {elapsed_ms:.1f}ms"
        )
        return results

    except Exception as exc:  # noqa: BLE001 - fail-soft tuyệt đối, không bao giờ raise ra ngoài
        logger.error(f"✗ Lỗi không mong đợi trong pageindex_search: {exc}")
        return []


def _format_results(results: list[dict[str, Any]]) -> str:
    """In kết quả dạng bảng: rank | score | category | source_url(section) | 100 ký tự đầu."""
    if not results:
        return "  (không có kết quả)"
    lines = [f"  {'#':>3} {'Score':>7} {'Type':<22} {'Category':<9} {'Section':<30} Content"]
    lines.append("  " + "-" * 130)
    for r in results:
        meta = r["metadata"]
        preview = r["content"][:80].replace("\n", " ")
        section = (meta.get("section") or "")[:28]
        lines.append(
            f"  {r['rank']:>3} {r['score']:>7.4f} {r.get('score_type', ''):<22} "
            f"{meta.get('category', ''):<9} {section:<30} {preview}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Task 8 - PageIndex Vectorless RAG")
    parser.add_argument("--upload", action="store_true", help="Chạy upload_documents()")
    parser.add_argument("--force", action="store_true", help="Upload lại toàn bộ, bỏ qua registry")
    args = parser.parse_args()

    if not PAGEINDEX_API_KEY:
        print("⚠ Thiếu PAGEINDEX_API_KEY trong .env. Đăng ký tại https://pageindex.ai để lấy key.")
        raise SystemExit(0)

    if args.upload:
        upload_documents(force=args.force)
        raise SystemExit(0)

    print("=" * 70)
    print("Task 8: PageIndex Vectorless RAG — Query")
    print("=" * 70)

    test_queries = [
        "tuition fee payment methods",
        "học phí thanh toán thế nào",
        "điều kiện xét học bổng",
        "công thức nấu phở",  # truy vấn nhiễu
    ]

    query_results: dict[str, list[dict[str, Any]]] = {}
    for q in test_queries:
        print(f'\nQuery: "{q}"')
        t0 = time.perf_counter()
        results = pageindex_search(q, top_k=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        print(f"  (độ trễ: {elapsed_ms:.0f}ms)")
        print(_format_results(results))
        query_results[q] = results

    try:
        try:
            from src.task5_semantic_search import format_results as format_semantic
            from src.task5_semantic_search import semantic_search
        except ImportError:
            from task5_semantic_search import format_results as format_semantic  # type: ignore[no-redef]
            from task5_semantic_search import semantic_search  # type: ignore[no-redef]

        for q in ["tuition fee payment methods", "điều kiện xét học bổng"]:
            print(f'\n{"=" * 70}\nSo sánh PageIndex vs Semantic — Query: "{q}"')
            print("\n[PageIndex]")
            print(_format_results(query_results.get(q, [])[:3]))
            print("\n[Semantic (Task 5)]")
            print(format_semantic(semantic_search(q, top_k=3)))
    except Exception as exc:  # noqa: BLE001 - phần so sánh chéo là bổ sung, lỗi không nên chặn phần chính
        print(f"\n⚠ Không so sánh được với Task 5: {exc}")
