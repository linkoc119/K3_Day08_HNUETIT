# Bài tập nhóm — University Services RAG Chatbot

## Trạng thái

Dự án đã hoàn thiện pipeline RAG, giao diện Streamlit và evaluation trên dữ liệu RMIT Vietnam.

- Dữ liệu: 4 PDF pháp lý, 5 bài viết JSON, 9 Markdown chuẩn hóa.
- ChromaDB: 372 chunks sau khi lọc menu/footer.
- Automated tests: 35/35 pass.
- PageIndex: 4/4 PDF đã xử lý `completed`; fallback live đã kiểm thử thành công.
- Golden dataset: 15 câu hỏi.

## Kiến trúc hệ thống

```text
PDF / JSON
    |
    v
Markdown chuẩn hóa
    |
    v
RecursiveCharacterTextSplitter (800 / overlap 100)
    |
    +--> AITeamVN/Vietnamese_Embedding --> Chroma cosine --> Semantic Search --+
    |                                                                         |
    +-------------------------------------------> BM25 Lexical Search ---------+
                                                                              v
                                                                    RRF (k=60)
                                                                              |
                                                                              v
                                                     AITeamVN/Vietnamese_Reranker
                                                                              |
                                      cosine gốc < 0.48                        v
Query -----------------------------------------> PageIndex fallback       Top-5 evidence
                                                                              |
                                                                              v
                                                        Reorder + LLM + Citation
                                                                              |
                                                                              v
                                                                  Streamlit chatbot
```

Corpus có cả tiếng Việt và tiếng Anh, vì vậy query được mở rộng bằng bộ thuật ngữ miền Việt–Anh trước semantic search và BM25. Fallback được quyết định bằng cosine gốc, không dùng điểm RRF hoặc logit reranker.

## Thành phần đã hoàn thiện

- [x] Task 1–3: thu thập và chuẩn hóa dữ liệu.
- [x] Task 4: chunk, embedding 1024 chiều và Chroma persistent.
- [x] Task 5–6: semantic search và BM25 trên cùng corpus chunks.
- [x] Task 7: RRF fusion và local Vietnamese cross-encoder reranking.
- [x] Task 8: PageIndex upload, registry idempotent và vectorless retrieval.
- [x] Task 9: hybrid retrieval, reranking và PageIndex fallback.
- [x] Task 10: generation có citation và từ chối khi thiếu evidence.
- [x] Streamlit chat, conversation history giới hạn và hiển thị nguồn.
- [x] RAGAS 15 câu, bốn metric và A/B hai cấu hình.

## Kết quả evaluation

| Metric | Score |
|---|---:|
| Faithfulness | 0.8122 |
| Answer Relevance | 0.8530 |
| Context Recall | 0.8667 |
| Context Precision | 0.9500 |

So sánh A/B và phân tích lỗi chi tiết nằm trong `evaluation/results.md`.

## Hướng dẫn chạy

```powershell
# Kích hoạt đúng môi trường hiện có
.\.venv\Scripts\Activate.ps1

# Cài dependencies tương thích
python -m pip install -r requirements.txt -c .pip-constraints.txt

# Chỉ cần chạy khi corpus thay đổi
$env:PYTHONUTF8 = "1"
python -m src.task4_chunking_indexing --reset

# Chạy chatbot
streamlit run app.py

# Chạy automated tests
python -m pytest tests/test_individual.py -q

# Chạy lại evaluation 15 câu
python group_project/evaluation/eval_pipeline.py
```

Các biến cần có trong `.env`: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` và `PAGEINDEX_API_KEY`. Không commit `.env` hoặc registry PageIndex.

## Phân công

| Thành viên | MSSV | Nhiệm vụ | Trạng thái |
|---|---|---|---|
| Nguyễn Văn Linh | 2A202601971 | Trưởng nhóm & RAG Architect: quản lý tiến độ, cấu hình môi trường/dependencies, tích hợp Task 9, tổng hợp README và điều phối demo | Hoàn thành |
| Nguyễn Duy Hoàng | 2A202601147 | Data & Indexing: Task 1–3, kiểm tra dữ liệu/metadata, chunking và xây dựng ChromaDB trong Task 4 | Hoàn thành |
| Ngô Hùng Phúc | 2A202601069 | Retrieval: Task 5–6, semantic search, BM25, query expansion song ngữ và hiệu chỉnh ngưỡng cosine | Hoàn thành |
| Nguyễn Ngọc Dương | 2A202601717 | Reranking & Generation: Task 7–8 và Task 10, RRF, Vietnamese Reranker, PageIndex fallback và generation có citation | Hoàn thành |
| Lê Văn Long | 2A202601711 | Frontend & Evaluation/QA: giao diện Streamlit, conversation memory, golden dataset, RAGAS A/B, automated tests và báo cáo kết quả | Hoàn thành |
