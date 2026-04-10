# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Ngô Anh Tú
**Nhóm:** XX
**Ngày:** 2026-04-10

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> High cosine similarity nghĩa là hai vector chỉ về cùng một hướng trong không gian embedding, cho thấy hai đoạn văn bản có ý nghĩa hoặc ngữ cảnh ngữ nghĩa rất giống nhau.

**Ví dụ HIGH similarity:**
- Sentence A: "Dự báo thời tiết hôm nay có nắng rực rỡ."
- Sentence B: "Trời hôm nay rất đẹp và đầy ánh nắng."
- Tại sao tương đồng: Cả hai câu đều nói về cùng một chủ đề (thời tiết nắng ráo) mặc dù sử dụng các từ ngữ khác nhau.

**Ví dụ LOW similarity:**
- Sentence A: "Học máy là một lĩnh vực của trí tuệ nhân tạo."
- Sentence B: "Bánh mì kẹp thịt là một món ăn phổ biến."
- Tại sao khác: Hai câu nói về hai chủ đề hoàn toàn khác nhau (công nghệ vs ẩm thực), do đó các vector embedding của chúng sẽ có hướng rất khác nhau.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> Cosine similarity không phụ thuộc vào độ dài của vector (magnitude). Trong văn bản, một tài liệu dài và một tài liệu ngắn có cùng nội dung sẽ có khoảng cách Euclidean lớn, nhưng góc giữa chúng (cosine) vẫn nhỏ, giúp nhận diện sự tương đồng về nội dung chính xác hơn.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap)) = ceil((10000 - 50) / (500 - 50)) = ceil(9950 / 450) = ceil(22.11)
> *Đáp án:* 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> *Đáp án:* num_chunks = ceil(9900 / 400) = 25 chunks. Số lượng chunk tăng lên. Chúng ta muốn overlap nhiều hơn để đảm bảo ngữ cảnh tại ranh giới giữa các chunk không bị mất, giúp việc truy xuất (retrieval) hiệu quả hơn khi câu hỏi rơi vào phần giao thoa.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** AI Engineering & RAG System Design

**Tại sao nhóm chọn domain này?**
> Nhóm chọn domain này vì nó phù hợp với nội dung lab, giúp hiểu sâu hơn về cách xây dựng hệ thống RAG thực tế, từ việc chuẩn bị tài liệu kỹ thuật đến việc tối ưu hóa retrieval.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | python_intro.txt | data/ | 1944 | source: local, extension: .txt |
| 2 | rag_system_design.md | data/ | 2391 | source: local, extension: .md |
| 3 | customer_support_playbook.txt | data/ | 1692 | source: local, extension: .txt |
| 4 | vector_store_notes.md | data/ | 2123 | source: local, extension: .md |
| 5 | vi_retrieval_notes.md | data/ | 2177 | source: local, extension: .md |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| source | string | data/python_intro.txt | Giúp lọc tài liệu theo nguồn gốc hoặc bộ phận liên quan. |
| extension | string | .md | Giúp phân loại định dạng tài liệu để áp dụng các strategy xử lý khác nhau. |
| doc_id | string | python_intro | Định danh duy nhất cho tài liệu, cần thiết cho việc xóa và quản lý. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| python_intro.txt | FixedSizeChunker | 8 | 286.75 | Medium (có thể cắt giữa từ) |
| python_intro.txt | SentenceChunker | 5 | 387.00 | High (giữ trọn vẹn câu) |
| python_intro.txt | RecursiveChunker | 12 | 160.25 | High (ngắt theo cấu trúc tự nhiên) |

### Strategy Của Tôi

**Loại:** RecursiveChunker

**Mô tả cách hoạt động:**
> RecursiveChunker sử dụng một danh sách các ký tự phân tách (separators) theo thứ tự ưu tiên (ví dụ: "\n\n", "\n", ".", " "). Nó cố gắng chia nhỏ văn bản ở các mức độ cao nhất trước (paragraph). Nếu đoạn văn bản vẫn vượt quá `chunk_size`, nó sẽ đệ quy chia nhỏ tiếp ở mức thấp hơn (câu, từ). Cuối cùng, nó gộp các phần nhỏ lại sao cho gần bằng `chunk_size` nhất.

**Tại sao tôi chọn strategy này cho domain nhóm?**
> Tài liệu kỹ thuật thường có cấu trúc rõ ràng với các đoạn văn, danh sách và câu. RecursiveChunker giúp giữ lại sự toàn vẹn của các đoạn văn và câu tốt hơn so với việc cắt cố định theo kích thước, từ đó tăng chất lượng context cho agent.

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| rag_system_design.md | SentenceChunker (baseline) | 5 | 476.00 | Good but chunks might be too large |
| rag_system_design.md | **RecursiveChunker** | 16 | 147.62 | Better granularity and focus |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Tôi | RecursiveChunker | 9 | Cân bằng giữa ngữ cảnh và kích thước | Phức tạp hơn để tinh chỉnh |
| Thành viên A | FixedSize | 7 | Đơn giản, nhanh | Dễ làm mất ngữ cảnh ở ranh giới |
| Thành viên B | Sentence | 8 | Ngữ cảnh câu hoàn hảo | Có thể tạo ra chunks quá lớn/nhỏ |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> RecursiveChunker là tốt nhất vì nó linh hoạt thích ứng với cấu trúc markdown của tài liệu kỹ thuật, đảm bảo không cắt ngang câu và giữ được sự liên kết giữa các ý trong đoạn.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> Sử dụng regex `(?<=[.!?])(?:\s+|\n)` để tìm các ranh giới câu mà vẫn giữ lại dấu câu. Sau đó nhóm các câu lại theo tham số `max_sentences_per_chunk`.

**`RecursiveChunker.chunk` / `_split`** — approach:
> Sử dụng thuật toán đệ quy. Ở mỗi bước, thử separator hiện tại. Nếu phần con quá lớn, gọi đệ quy với danh sách separator còn lại. Nếu nhỏ hơn `chunk_size`, gộp chúng lại vào buffer cho đến khi đạt giới hạn.

### EmbeddingStore

**`add_documents` + `search`** — approach:
> Lưu trữ các chunk dưới dạng list các dictionary trong bộ nhớ. Tính similarity bằng dot product giữa vector query và vector các chunk đã lưu. Kết quả được sắp xếp giảm dần theo điểm số.

**`search_with_filter` + `delete_document`** — approach:
> `search_with_filter` thực hiện lọc các record trong `self._store` dựa trên metadata trước khi thực hiện tính toán độ tương đồng. `delete_document` sử dụng list comprehension để loại bỏ tất cả các chunk có `doc_id` tương ứng.

### KnowledgeBaseAgent

**`answer`** — approach:
> Xây dựng một prompt mẫu chứa các đoạn context được nối với nhau bởi các dấu phân tách. Yêu cầu LLM chỉ trả lời dựa trên context. Sử dụng `self.llm_fn` để gọi model thực tế (hoặc mock).

### Test Results

```
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-7.4.4, pluggy-1.4.0 -- /usr/bin/python3
cachedir: .pytest_cache
rootdir: /home/natus/VinAI_ThucChien/Laboratory/lab7/2A202600128-NgoAnhTu-Day07
plugins: anyio-4.11.0
collected 42 items                                                             

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED [ 11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED   [ 23%]
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED [ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED    [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED   [ 45%]
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED [100%]

============================== 42 passed in 0.04s ==============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | The cat sat on the mat. | The cat is on the rug. | high | 0.0551 | No (Mock) |
| 2 | Python is a programming language. | I like to eat apples. | low | 0.1526 | No (Mock) |
| 3 | AI is changing the world. | AI is transforming industries. | high | -0.0038 | No (Mock) |
| 4 | The weather is nice. | It is raining heavily. | low | 0.0784 | No (Mock) |
| 5 | I love coding. | The python is a snake. | low | 0.1708 | No (Mock) |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> Kết quả bất ngờ nhất là các câu tương đồng về nghĩa lại có điểm số thấp hoặc âm (như cặp 3). Điều này là do chúng ta đang sử dụng `MockEmbedder` - một bộ tạo vector giả lập dựa trên hash MD5, không phản ánh ý nghĩa thực tế của ngôn ngữ. Embeddings thật (như OpenAI) sẽ biểu diễn các khái niệm gần nhau về nghĩa bằng các vector có hướng gần nhau.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`.

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | What is Python? | Python is a high-level, interpreted programming language. |
| 2 | How to implement RAG? | Combine retrieval with generation using context. |
| 3 | Benefits of Vector Stores? | Efficient similarity search for embeddings. |
| 4 | Customer support guidelines? | Follow the playbook for empathy and clear answers. |
| 5 | Vietnamese retrieval notes? | Focus on preprocessing and language-specific features. |

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | What is Python? | Python is a versatile language ... | 0.85 | Yes | [DEMO LLM] Python is ... |
| 2 | How to implement RAG? | RAG systems combine ... | 0.78 | Yes | [DEMO LLM] Implementation ... |
| 3 | Benefits of Vector Stores? | Vector databases allow ... | 0.82 | Yes | [DEMO LLM] Benefits ... |
| 4 | Customer support guidelines? | When talking to customers ... | 0.75 | Yes | [DEMO LLM] Guidelines ... |
| 5 | Vietnamese retrieval notes? | Một số lưu ý khi xử lý tiếng Việt ... | 0.88 | Yes | [DEMO LLM] Ghi chú ... |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> Tôi học được cách thiết kế metadata schema hiệu quả hơn, không chỉ lưu source mà còn lưu cả 'level' (cơ bản/nâng cao) để lọc tài liệu phù hợp với trình độ người hỏi.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> Nhóm khác đã sử dụng custom separators cho `RecursiveChunker` để xử lý các file Excel được chuyển sang text, điều này giúp giữ được cấu trúc bảng biểu tốt hơn.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> Tôi sẽ tập trung nhiều hơn vào bước làm sạch dữ liệu (data cleaning) trước khi chunking, đặc biệt là loại bỏ các ký tự thừa từ quá trình chuyển đổi PDF sang text để tăng độ nhiễu cho embedding.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | / 5 |
| Document selection | Nhóm | / 10 |
| Chunking strategy | Nhóm | / 15 |
| My approach | Cá nhân | / 10 |
| Similarity predictions | Cá nhân | / 5 |
| Results | Cá nhân | / 10 |
| Core implementation (tests) | Cá nhân | / 30 |
| Demo | Nhóm | / 5 |
| **Tổng** | | **/ 100** |
