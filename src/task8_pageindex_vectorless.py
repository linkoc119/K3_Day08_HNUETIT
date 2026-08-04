"""
Task 8 — PageIndex Vectorless RAG Wrapper.

Directs calls to src/task8_pageindex.py.
"""

from src.task8_pageindex import (
    load_documents,
    upload_documents,
    pageindex_search,
    main,
)

__all__ = ["load_documents", "upload_documents", "pageindex_search", "main"]

if __name__ == "__main__":
    main()
