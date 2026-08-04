# Kế hoạch hoàn thiện University Services RAG

## 1. Phạm vi và trạng thái

Tài liệu này là backlog triển khai chính thức và biên bản trạng thái hoàn thiện của dự án. Dữ liệu đã được cung cấp và pipeline local đã được triển khai, index, kiểm thử và đánh giá.

Trạng thái hiện tại:

- [x] Đã đọc `README.md`, `LAB_GUIDE.md`, `day8-lab-rag-pipeline.md`, `group_project/README.md` và mẫu báo cáo evaluation.
- [x] Đã chốt kiến trúc và model theo yêu cầu của người dùng.
- [x] Đã kiểm tra cache model trên máy.
- [x] Dữ liệu đã có đủ trong `data/landing/legal/` và `data/landing/news/`.
- [x] Đã triển khai Task 1-10, chatbot và evaluation; 35/35 test pass.


Kết quả kiểm chứng hiện tại:

- Chroma collection: 372 chunks sạch từ 9 tài liệu Markdown.
- Calibration cosine: câu đúng miền 0,509–0,596; câu nhiễu 0,237–0,306; threshold giữ ở 0,48.
- Automated tests: 35/35 pass.
- RAGAS trên 15 câu: Faithfulness 0,8122; Answer Relevance 0,8530; Context Recall 0,8667; Context Precision 0,9500.
- PageIndex: 4/4 PDF đã upload, trạng thái `completed`; direct search và Task 9 fallback đều trả evidence thật.

## 2. Kiến trúc đã chốt

```text
Dữ liệu PDF/DOCX/JSON/HTML
          |
          v
Chuẩn hóa thành Markdown
          |
          v
RecursiveCharacterTextSplitter (800 ký tự, overlap 100)
          |
          v
AITeamVN/Vietnamese_Embedding (1024 chiều)
          |
          v
ChromaDB (cosine, persistent local store)
          |
          +---------------- Semantic Search -----------------+
          |                                                   |
          +---------------- BM25 Lexical Search --------------+
                                                              v
                                                     RRF Candidate Fusion
                                                              |
                                                              v
                                            AITeamVN/Vietnamese_Reranker
                                                              |
                           cosine gốc yếu                      v
Query ---------------------------> PageIndex fallback     Top-k context
                                                              |
                                                              v
                                               Reorder + LLM + Citation
                                                              |
                                                              v
                                                    Streamlit Chatbot
```

Các quyết định kỹ thuật bắt buộc:

| Thành phần | Lựa chọn |
|---|---|
| Embedding | `AITeamVN/Vietnamese_Embedding` |
| Embedding dimension | 1024 |
| Max sequence length của model | 2048 tokens |
| Chunking | `RecursiveCharacterTextSplitter` |
| Chunk size / overlap ban đầu | 800 / 100 ký tự |
| Vector store | ChromaDB, persistent tại `chroma_db/` |
| Dense retrieval | Semantic search trên ChromaDB |
| Sparse retrieval | BM25 (`rank-bm25`) |
| Fusion | Reciprocal Rank Fusion, `k=60` |
| Cross-encoder reranker | `AITeamVN/Vietnamese_Reranker` |
| Reranker max sequence length | 2304 tokens: query tối đa 256, passage tối đa 2048 |
| Fallback | PageIndex vectorless retrieval |
| Generation | LLM có citation và từ chối trả lời khi thiếu evidence |

Model embedding công bố similarity function là dot product. Khi dùng Chroma cosine, embeddings sẽ được chuẩn hóa (`normalize_embeddings=True`) để dot product của vector chuẩn hóa tương đương cosine similarity. Collection Chroma phải khai báo cosine space và semantic score phải được quy đổi về hướng “càng lớn càng tốt”.

## 3. Trạng thái model trên máy

Hai model đã được tải trong Hugging Face cache mặc định:

### Embedding

- Model: `AITeamVN/Vietnamese_Embedding`
- Cache: `C:\Users\xiaoxin\.cache\huggingface\hub\models--AITeamVN--Vietnamese_Embedding`
- Revision `main`: `dea33aa1ab339f38d66ae0a40e6c40e0a9249568`
- Có `model.safetensors`, tokenizer, SentenceTransformer modules và config.
- Tổng dung lượng cache quan sát được: khoảng 2,293,239,092 bytes.

### Reranker

- Model: `AITeamVN/Vietnamese_Reranker`
- Cache: `C:\Users\xiaoxin\.cache\huggingface\hub\models--AITeamVN--Vietnamese_Reranker`
- Revision `main`: `f536976248403314225d7fdfdbc87f0e9516a54e`
- Có `model.safetensors`, tokenizer và config.
- Tổng dung lượng cache quan sát được: khoảng 2,276,147,405 bytes.

Khi bắt đầu triển khai sẽ thực hiện thêm smoke test với `local_files_only=True`. Việc file tồn tại trong cache xác nhận model đã tải, nhưng smoke test mới xác nhận phiên bản `torch`, `transformers`, `sentence-transformers` và tokenizer trên môi trường hiện tại tương thích hoàn toàn.

## 4. Backlog theo Task 1-10

### Task 1 - Thu thập tài liệu chính sách

- [x] Kiểm tra có ít nhất 3 PDF/DOCX trong `data/landing/legal/`.
- [x] Kiểm tra tài liệu thuộc đúng domain: học phí, học bổng, ký túc xá, đăng ký học phần hoặc dịch vụ sinh viên.
- [x] Chuẩn hóa tên file và lưu URL/nguồn/ngày thu thập.
- [x] Không tự thay thế dữ liệu của người dùng nếu chưa được yêu cầu.

Hoàn thành khi có ít nhất 3 file hợp lệ và test Task 1 pass.

### Task 2 - Thu thập bài viết/thông báo

- [x] Kiểm tra có ít nhất 5 JSON/HTML trong `data/landing/news/`.
- [x] Mỗi bài phải có `title`, `source_url`, `crawl_date` và nội dung.
- [x] Nếu dữ liệu người dùng chưa đủ, chỉ crawl bổ sung sau khi được cho phép.
- [x] Bảo đảm UTF-8 và loại bỏ bản ghi rỗng/trùng URL.

Hoàn thành khi có ít nhất 5 bài hợp lệ và test Task 2 pass.

### Task 3 - Chuẩn hóa Markdown

- [x] Hoàn thiện `src/task3_convert_markdown.py`.
- [x] PDF/DOCX dùng MarkItDown; JSON/HTML đọc và trích nội dung có kiểm soát.
- [x] Giữ cấu trúc `legal/` và `news/` trong `data/standardized/`.
- [x] Thêm metadata ở đầu file Markdown hoặc giữ metadata sidecar nhất quán.
- [x] Kiểm tra file output không rỗng, không chứa lỗi encoding và giữ được heading cần thiết.

Hoàn thành khi mỗi đầu vào hợp lệ có một Markdown tương ứng và test Task 3 pass.

### Task 4 - Chunking, embedding và indexing

- [x] Hoàn thiện `load_documents()`.
- [x] Dùng `RecursiveCharacterTextSplitter` với cấu hình ban đầu:
  - `chunk_size=800`
  - `chunk_overlap=100`
  - separators ưu tiên: `\n\n`, `\n`, `. `, ` `, `""`.
- [x] Mỗi chunk có ID ổn định và metadata: source, path, document type, title, URL nếu có, chunk index.
- [x] Load `AITeamVN/Vietnamese_Embedding` bằng `SentenceTransformer`.
- [x] Đặt `max_seq_length=2048`, encode theo batch và `normalize_embeddings=True`.
- [x] Xác nhận embedding có đúng 1024 chiều.
- [x] Tạo Chroma collection persistent với cosine distance.
- [x] Index idempotent: chạy lại không nhân đôi chunk; khi rebuild phải dùng collection/version rõ ràng.

Hoàn thành khi ChromaDB có toàn bộ chunks, dimension đúng và test Task 4 pass.

### Task 5 - Semantic Search

- [x] Hoàn thiện `semantic_search(query, top_k)`.
- [x] Encode query bằng đúng model và cách normalize của Task 4.
- [x] Query Chroma và trả về `content`, `score`, `metadata`, `source`.
- [x] Chuyển cosine distance thành similarity nhất quán, sắp xếp giảm dần.
- [x] Xử lý query rỗng, `top_k <= 0`, collection chưa tồn tại và thiếu model.

Hoàn thành khi output đúng schema, score giảm dần và test Task 5 pass.

### Task 6 - Lexical Search BM25

- [x] Hoàn thiện `build_bm25_index()` và `lexical_search()`.
- [x] Dùng cùng corpus chunks với Chroma, không tạo một corpus khác nội dung.
- [x] Tokenize tiếng Việt theo cách nhất quán; baseline có thể lowercase + Unicode-aware word tokens.
- [x] Lưu chunk ID để kết quả BM25 và semantic có thể deduplicate khi fusion.
- [x] Trả output cùng schema với semantic search.

Hoàn thành khi BM25 tìm được keyword/tên riêng/số hiệu chính xác và test Task 6 pass.

### Task 7 - RRF fusion và Vietnamese reranker

Task này có hai tầng khác nhau, không nhập làm một:

1. RRF gộp thứ hạng từ Semantic Search và BM25.
2. Cross-encoder reranker chấm lại candidate pool sau RRF.

- [x] Giữ hàm `rerank_rrf()` để tương thích test của starter repo.
- [x] Deduplicate bằng chunk ID hoặc khóa ổn định `source + chunk_index`.
- [x] Tính `RRF(d) = sum(1 / (60 + rank(d)))` với rank bắt đầu từ 1.
- [x] Không cộng trực tiếp cosine score với BM25 score.
- [x] Load `AITeamVN/Vietnamese_Reranker` bằng `AutoTokenizer` và `AutoModelForSequenceClassification`.
- [x] Tạo cặp `[query, candidate_content]`, tokenize với truncation và `max_length=2304`.
- [x] Inference bằng `torch.no_grad()`/`torch.inference_mode()`, batch phù hợp thiết bị.
- [x] Dùng raw logit để sắp xếp; nếu cần hiển thị xác suất thì sigmoid chỉ dùng cho UI, không dùng làm fallback threshold.
- [x] Trả top-k candidates kèm `rrf_score` và `rerank_score` tách biệt.

Cấu hình ban đầu đề xuất: lấy 10 kết quả semantic + 10 BM25, RRF lấy tối đa 20 candidates, reranker chấm top 10-20 và trả top 5. Số batch sẽ điều chỉnh sau khi kiểm tra CPU/GPU và RAM/VRAM.

Hoàn thành khi RRF và cross-encoder đều chạy, kết quả được sắp lại đúng và test Task 7 pass.

### Task 8 - PageIndex vectorless fallback

- [x] Tạo tài khoản PageIndex và lấy `PAGEINDEX_API_KEY`.
- [x] Đã upload 4 PDF gốc trong `data/landing/legal/` lên PageIndex sau khi người dùng xác nhận.
- [x] Có thể upload Markdown qua Markdown Processing API nếu file giữ heading tốt; không mặc định convert Markdown ngược thành PDF.
- [x] Lưu registry cục bộ gồm `local_path`, file hash, `doc_id`, trạng thái và thời điểm upload để không upload trùng.
- [x] Poll trạng thái xử lý với timeout, backoff và thông báo lỗi rõ ràng.
- [x] Chỉ query tài liệu đã ở trạng thái `completed`/`retrieval_ready`.
- [x] Hoàn thiện `pageindex_search(query, top_k)` và chuẩn hóa output theo schema chung.
- [x] Cô lập adapter PageIndex trong Task 8 vì retrieval endpoint hiện được tài liệu chính thức đánh dấu legacy.

Chi tiết luồng Task 8 nằm ở mục 5.

### Task 9 - Retrieval pipeline hoàn chỉnh

- [x] Chạy semantic và BM25.
- [x] RRF fusion và deduplicate.
- [x] Chạy Vietnamese reranker trên candidate pool.
- [x] Dùng cosine similarity gốc tốt nhất để quyết định fallback.
- [x] Tuyệt đối không dùng RRF score hoặc reranker logit cho điều kiện fallback.
- [x] Nếu dense retrieval rỗng/yếu, gọi `pageindex_search()`.
- [x] Trả top-k theo schema thống nhất và giữ đầy đủ score provenance.

Ngưỡng `0.48` trong lab chỉ là giá trị khởi đầu. Vì đã đổi embedding model, ngưỡng sẽ được hiệu chỉnh bằng tập câu hỏi in-domain và out-of-domain. Cấu hình cuối nên đặt trong hằng số hoặc biến môi trường thay vì rải hard-code.

Hoàn thành khi hybrid, reranking và fallback đều có test riêng; test Task 9 pass.

### Task 10 - Generation có citation

- [x] Hoàn thiện `reorder_for_llm()` theo chiến lược đặt evidence mạnh ở đầu và cuối.
- [x] Format context có source/title/year/URL/chunk ID.
- [x] Prompt bắt buộc citation dạng `[Nguồn, Năm]` ngay sau claim.
- [x] Nếu context không đủ, trả đúng câu `I cannot verify this information`.
- [x] Trả cả `answer` và `sources` để UI/evaluation sử dụng.
- [x] Không cho LLM tự tạo nguồn không xuất hiện trong context.

Hoàn thành khi citation kiểm chứng được, refusal hoạt động và test Task 10 pass.

## 5. Task 8 sẽ được thực hiện như thế nào

### 5.1 Vai trò của PageIndex

PageIndex không thay thế ChromaDB trong luồng chính. Nó là nhánh fallback cho trường hợp tìm kiếm theo chunk yếu hoặc câu hỏi cần hiểu cấu trúc lớn của tài liệu. PageIndex tạo một cây giống mục lục từ tài liệu, sau đó dùng reasoning/tree search để tìm section liên quan mà không dựa trên vector database và không chia tài liệu thành các chunk nhân tạo.

### 5.2 Giai đoạn upload một lần

```text
PDF gốc
  -> PageIndex submit_document
  -> nhận doc_id
  -> poll get_document(doc_id)
  -> chờ status=completed
  -> kiểm tra tree/retrieval_ready
  -> ghi doc_id vào registry cục bộ
```

Registry dự kiến: `data/pageindex_documents.json`. Ví dụ logic dữ liệu:

```json
{
  "tuition-fees-rmit.pdf": {
    "sha256": "...",
    "doc_id": "pi-...",
    "status": "completed"
  }
}
```

Hash giúp tránh upload lại một file không thay đổi. API key chỉ đặt trong `.env`, không ghi vào registry hoặc commit Git.

### 5.3 Giai đoạn query khi fallback

```text
Query
  -> chọn doc_id có khả năng liên quan
  -> gửi retrieval request cho từng doc_id đã chọn
  -> nhận retrieval_id
  -> poll đến completed
  -> parse retrieved_nodes/relevant_contents
  -> flatten + deduplicate
  -> gán rank score nội bộ
  -> trả tối đa top_k theo schema chung
```

Schema trả về:

```python
{
    "content": "Nội dung section PageIndex lấy được",
    "score": 1.0 / rank,
    "metadata": {
        "doc_id": "pi-...",
        "document": "tuition-fees-rmit.pdf",
        "node_id": "...",
        "section": "...",
        "page_index": 10
    },
    "source": "pageindex"
}
```

PageIndex legacy retrieval không cung cấp score tương đương cosine. `1/rank` ở đây chỉ là điểm sắp xếp nội bộ, không được so với threshold của semantic search.

### 5.4 Chọn tài liệu khi có nhiều doc_id

PageIndex retrieval làm việc theo `doc_id`, nên trước khi query cần chọn tài liệu. Với bộ dữ liệu nhỏ của lab, phương án an toàn ban đầu là:

1. Lưu tên, loại và mô tả ngắn của từng tài liệu trong registry.
2. Dùng keyword/BM25 ở cấp document để chọn 1-3 tài liệu có khả năng liên quan.
3. Gọi PageIndex retrieval trên các `doc_id` đó.
4. Gộp node trả về và giới hạn top-k.

Không gọi mọi tài liệu cho mọi query nếu số tài liệu tăng, vì chậm và tốn quota.

### 5.5 API/SDK dự kiến

- SDK: `pip install -U pageindex` và `PageIndexClient(api_key=...)`.
- Upload PDF: `submit_document(path)` và nhận `doc_id`.
- Kiểm tra document: `get_document(doc_id)`.
- Nếu Python SDK không expose đầy đủ retrieval legacy, dùng `requests` trực tiếp với các endpoint chính thức:
  - `POST https://api.pageindex.ai/doc/`
  - `GET https://api.pageindex.ai/doc/{doc_id}/`
  - `POST https://api.pageindex.ai/retrieval/`
  - `GET https://api.pageindex.ai/retrieval/{retrieval_id}/`
- Luôn log response schema thật ở chế độ debug trước khi viết parser, vì API có thể thay đổi.

Tài liệu PageIndex hiện khuyên dùng Chat API cho phần lớn use case và đánh dấu Retrieval API là legacy. Tuy nhiên bài lab cần trả về evidence nodes theo `pageindex_search()`, nên adapter retrieval vẫn phù hợp hơn Chat API. Adapter sẽ được cô lập để có thể thay bằng API mới mà không ảnh hưởng Task 9.

### 5.6 Xử lý lỗi bắt buộc

- Thiếu API key: báo cấu hình thiếu, không crash import toàn pipeline.
- Upload/query timeout: dừng polling sau thời gian giới hạn.
- HTTP 401/403: báo key/quyền truy cập.
- HTTP 429: exponential backoff có giới hạn.
- Document chưa sẵn sàng: không query và không đánh dấu completed giả.
- Response đổi schema: log JSON rút gọn và bỏ item lỗi thay vì trả nội dung rỗng.
- PageIndex không có kết quả: Task 10 phải từ chối xác minh thay vì bịa.

## 6. Tích hợp chatbot và evaluation

### Streamlit

- [x] Kết nối `retrieve()` -> `generate_with_citation()`.
- [x] Conversation memory có giới hạn.
- [x] Hiển thị citation, source, retrieval source và các score riêng biệt.
- [x] Cho phép điều chỉnh top-k nhưng không làm thay đổi các hằng số model tùy tiện.

### RAGAS

- [x] Mở rộng golden dataset từ 3 lên ít nhất 15 câu.
- [x] Đo Faithfulness, Answer Relevance, Context Recall, Context Precision.
- [x] So sánh tối thiểu:
  - Config A: Semantic + BM25 + RRF + Vietnamese Reranker.
  - Config B: Semantic-only, không reranker.
- [x] Điền bảng kết quả, bottom 3, root cause và recommendations trong `results.md`.

## 7. Thứ tự triển khai sau khi có dữ liệu

1. Audit dữ liệu và metadata.
2. Hoàn thiện Task 1-3.
3. Smoke test hai model ở chế độ offline/local cache.
4. Hoàn thiện Task 4 và rebuild ChromaDB.
5. Hoàn thiện Task 5-6.
6. Hoàn thiện RRF và Vietnamese Reranker ở Task 7.
7. Hoàn thiện/upload/query PageIndex ở Task 8.
8. Tích hợp Task 9-10.
9. Chạy `pytest tests/test_individual.py -v` đến khi đạt 35/35.
10. Hoàn thiện Streamlit, golden dataset, RAGAS A/B report.
11. Chạy smoke test end-to-end và chuẩn bị demo.

## 8. Điều kiện nghiệm thu cuối

- [x] Task 1-10 hoàn chỉnh và 35/35 automated tests pass.
- [x] Dữ liệu nguồn, Markdown và ChromaDB nhất quán.
- [x] Embedding và reranker đúng model người dùng chỉ định.
- [x] Không tải lại model nếu cache cục bộ hợp lệ.
- [x] Hybrid retrieval dùng RRF, sau đó mới cross-encoder reranking.
- [x] Fallback dựa trên cosine gốc đã hiệu chỉnh.
- [x] PageIndex trả evidence có metadata truy vết; kiểm thử fallback Task 9 trả 3/3 kết quả `source=pageindex`.
- [x] Answer có citation; thiếu evidence thì từ chối xác minh.
- [x] Chatbot hoạt động và hiển thị nguồn.
- [x] Evaluation có ít nhất 15 câu, 4 metrics và 2 configs.
- [x] `results.md` có số liệu thật và phân tích lỗi.

## 9. Tài liệu kỹ thuật tham khảo

- Embedding model: https://huggingface.co/AITeamVN/Vietnamese_Embedding
- Reranker model: https://huggingface.co/AITeamVN/Vietnamese_Reranker
- PageIndex repository: https://github.com/VectifyAI/PageIndex
- PageIndex Getting Started: https://docs.pageindex.ai/getting-started
- PageIndex SDK: https://docs.pageindex.ai/sdk
- PageIndex API Reference: https://docs.pageindex.ai/api-reference
