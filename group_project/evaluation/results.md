# RAG Evaluation Results

- Framework: RAGAS
- Evaluated cases: 15

## RAGAS scores

| Metric | Score |
|---|---:|
| faithfulness | 0.8122 |
| answer_relevancy | 0.8530 |
| context_recall | 0.8667 |
| context_precision | 0.9500 |

## A/B retrieval diagnostic

| Config | Faithfulness proxy | Relevance proxy | Context recall | Context precision |
|---|---:|---:|---:|---:|
| hybrid_rrf_vietnamese_reranker | 0.6291 | 0.7583 | 0.9333 | 0.5067 |
| dense_only | 0.5468 | 0.7470 | 1.0000 | 0.5067 |

## Bottom retrieval cases observed

1. `Nếu người nhận học bổng trượt một môn...` — tài liệu học phí cạnh tranh mạnh với điều khoản học bổng.
2. `Một sinh viên được nhận tối đa bao nhiêu học bổng...` — câu hỏi Việt, bằng chứng gốc hoàn toàn bằng tiếng Anh.
3. `Chương trình học bổng năm 2026 có bao nhiêu suất...` — dense-only xếp đúng nguồn sau nhiều chunk học phí.

## Root causes and recommendations

- Corpus song ngữ gây lexical mismatch; hệ thống đã thêm query expansion miền Việt–Anh trước dense và BM25.
- Các trang crawl chứa menu/footer lặp lại; hệ thống đã lọc chunk nhiều Markdown links trước indexing.
- Tài liệu học phí dài chiếm nhiều candidate; nên thử per-document diversity hoặc giới hạn số chunk mỗi nguồn.
- Nên bổ sung thêm golden cases cho điều khoản học bổng mỗi khi corpus thay đổi.

## PageIndex live fallback validation

- Uploaded documents: 4/4 legal PDFs.
- Processing status: all `completed`.
- Direct test query: `Tiền đặt cọc thuê nhà thường bằng bao nhiêu tháng tiền thuê?`
- Top evidence: `accommodation-services-rmit.pdf`, section `Deposit & Advance Payment`.
- Evidence correctly states a security deposit of 1–2 months' rent.
- Task 9 forced-fallback test (`score_threshold=0.99`): 3/3 returned items had `source=pageindex`.
- Registry is stored locally at `data/pageindex_documents.json` and ignored by Git.

## Notes

- RAGAS is the primary four-metric evaluation.
- A/B proxy scores are deterministic diagnostics; they do not replace RAGAS judge scores.
- PageIndex is invoked only when raw dense cosine is below the calibrated threshold.
