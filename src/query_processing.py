"""Lightweight bilingual query expansion for the Vietnamese/English corpus."""
from __future__ import annotations

DOMAIN_TERMS = {
    "học phí": "tuition fee fees",
    "học bổng": "scholarship",
    "học kỳ": "semester",
    "hạn đóng": "payment deadline",
    "hạn chót": "deadline",
    "đóng tiền": "payment pay",
    "đăng ký": "registration enrolment enrol",
    "thêm lớp": "add classes courses",
    "rút lớp": "drop classes courses withdraw",
    "môn học": "course subject",
    "trượt môn": "fail failed course",
    "trượt": "fail failed",
    "người nhận học bổng": "scholarship recipient",
    "người nhận": "recipient",
    "tối đa": "maximum",
    "cùng lúc": "at a time",
    "một sinh viên": "one student",
    "ký túc xá": "accommodation housing dormitory",
    "chỗ ở": "accommodation housing",
    "thuê nhà": "rent rental landlord",
    "đặt cọc": "security deposit",
    "báo trước": "notice notify in advance",
    "thư viện": "library",
    "sinh viên": "student",
    "năm": "year",
}


def expand_query(query: str) -> str:
    """Append English domain equivalents without removing the original query."""
    lowered = (query or "").casefold()
    additions = [english for vietnamese, english in DOMAIN_TERMS.items() if vietnamese in lowered]
    return f"{query.strip()} {' '.join(additions)}".strip()