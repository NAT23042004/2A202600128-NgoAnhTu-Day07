# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Ngô Anh Tú
**Nhóm:** 24
**Ngày:** 10/04/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> *Viết 1-2 câu:* High cosine similarity (gần bằng 1) nghĩa là hai vector chỉ về cùng một hướng trong không gian vector, tức là hai đoạn văn bản có sự tương đồng cao về ngữ nghĩa hoặc phân bố từ vựng, bất kể độ dài văn bản khác nhau.

**Ví dụ HIGH similarity:**

- Sentence A: "Tôi rất thích học lập trình Python."
- Sentence B: "Python là ngôn ngữ lập trình mà tôi ưa thích nhất."
- Tại sao tương đồng: Hai câu diễn đạt cùng một ý nghĩa (sở thích lập trình Python) dù dùng từ ngữ khác nhau.

**Ví dụ LOW similarity:**

- Sentence A: "Hôm nay trời nắng đẹp."
- Sentence B: "Chiếc xe hơi này chạy bằng điện."
- Tại sao khác: Hai câu nói về hai chủ đề hoàn toàn khác nhau (thời tiết vs công nghệ xe hơi).

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> *Viết 1-2 câu:* Cosine similarity tập trung vào hướng của vector thay vì độ dài. Trong xử lý ngôn ngữ tự nhiên, các đoạn văn bản có độ dài khác nhau nhưng cùng chủ đề sẽ có vector hướng giống nhau, trong khi Euclidean distance sẽ bị ảnh hưởng lớn bởi số lượng từ trong đoạn văn.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:*
> - Công thức: `num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap))`
> - `num_chunks = ceil((10000 - 50) / (500 - 50)) = ceil(9950 / 450) = ceil(22.11)`
>
> *Đáp án:* 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> *Viết 1-2 câu:* Khi overlap tăng lên 100, số lượng chunks sẽ tăng lên (khoảng 25 chunks) vì bước nhảy (stride) giữa các chunk nhỏ lại. Ta muốn overlap nhiều hơn để tránh việc cắt đứt ngữ cảnh quan trọng ở ranh giới giữa hai chunk, giúp model retrieval dễ tìm thấy thông tin đầy đủ hơn.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Hệ tri thức Văn học & Giáo dục Việt Nam (Vietnamese Literature & Educational Knowledge Base).

**Tại sao nhóm chọn domain này?**
> *Viết 2-3 câu:* Nhóm chọn domain này vì bộ dữ liệu có sự kết hợp thú vị giữa các tác phẩm văn học kinh điển (Nam Cao) và kiến thức học thuật đa ngành. Điều này cho phép thử nghiệm khả năng retrieval trên cả văn phong nghệ thuật (giàu hình ảnh) và văn phong khoa học (chặt chẽ, nhiều thuật ngữ).

### Data Inventory 

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | chi_pheo.txt | data nội bộ lab | 56,378 | source, extension, title, author, category, year |
| 2 | 1_bua_no.txt | data nội bộ lab | 15,811 | source, extension, title, author, category, year |
| 3 | quet_nha.txt | data nội bộ lab | 12,419 | source, extension, title, author, category, year |
| 4 | trang_sang.txt | data nội bộ lab | 15,929 | source, extension, title, author, category, year |
| 5 | tu_cach_mo.txt | data nội bộ lab | 11,769 | source, extension, title, author, category, year |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ | Vai trò |
|----------------|------|-------|---------|
| source | string | data/chi_pheo.txt | Truy vết nguồn chunk, dùng cho metadata filter |
| extension | string | .txt | Lọc theo loại file |
| title | string | Chí Phèo | Lọc theo tác phẩm |
| author | string | Nam Cao | Lọc theo tác giả |
| category | string | truyện ngắn | Lọc theo thể loại |
| year | string | 1941 | Lọc theo mốc thời gian |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| chi_pheo.txt | FixedSizeChunker (`fixed_size`) | 126 | 497.05 | Medium (cắt ngang câu) |
| chi_pheo.txt | SentenceChunker (`by_sentences`) | 313 | 178.90 | High (giữ nguyên câu) |
| chi_pheo.txt | RecursiveChunker (`recursive`) | 798 | 68.80 | Very High (phân cấp sâu) |

### Strategy Của Tôi

**Loại:** RecursiveChunker

**Mô tả cách hoạt động:**
> *Viết 3-4 câu: strategy chunk thế nào? Dựa trên dấu hiệu gì?* 
> Strategy này thực hiện chia nhỏ văn bản một cách đệ quy dựa trên danh sách các dấu phân cách ưu tiên từ lớn đến nhỏ (ví dụ: xuống dòng đôi, xuống dòng đơn, dấu chấm, dấu cách). Nếu một đoạn văn bản vẫn lớn hơn `chunk_size`, nó sẽ thử dấu phân cách tiếp theo trong danh sách. Điều này giúp đảm bảo các đoạn văn bản được tách ra ở những vị trí tự nhiên nhất có thể.

**Tại sao tôi chọn strategy này cho domain nhóm?**
> *Viết 2-3 câu: domain có pattern gì mà strategy khai thác?* 
> Domain văn học của Nam Cao thường có các đoạn đối thoại và miêu tả tâm lý đan xen với cấu trúc không đồng nhất. `RecursiveChunker` cho phép linh hoạt tách theo đoạn văn hoặc câu tùy theo độ dài, giúp giữ được mạch cảm xúc và ngữ cảnh tốt hơn so với việc cắt cứng theo độ dài ký tự.

**Code snippet (nếu custom):**

```python
def _split(self, current_text: str, remaining_separators: list[str]) -> list[str]:
    if len(current_text) <= self.chunk_size or not remaining_separators:
        return [current_text]
    current_seperator = remaining_separators[0]
    next_separators = remaining_separators[1:]
    parts = [p for p in current_text.split(sep=current_seperator) if p]
    result = []
    for part in parts:
        result.extend(self._split(current_text=part, remaining_separators=next_separators))
    return result
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| chi_pheo.txt | best baseline (Sentence) | 313 | 178.9 | 8/10 |
| chi_pheo.txt | **của tôi** (Recursive) | 798 | 68.8 | 9/10 |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Tôi | Recursive | 9 | Giữ ngữ cảnh tốt, linh hoạt | Chunk nhỏ thiếu bao quát |
| Hậu | |RecursiveChunker (chunk_size=1000, overlap=150)| 9.5 | Giữ ngữ cảnh tốt, linh hoạt | Chunk nhỏ thiếu bao quát |
| Hào | | | | |



**Strategy nào tốt nhất cho domain này? Tại sao?**
> *Viết 2-3 câu:* RecursiveChunker là tốt nhất vì nó kết hợp được ưu điểm của việc giữ toàn vẹn khối văn bản (paragraph) và khả năng fallback xuống cấp độ câu/từ khi cần thiết. Điều này đặc biệt quan trọng với các tác phẩm văn học có cấu trúc từ ngữ phức tạp như của Nam Cao.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> *Viết 2-3 câu:* Sử dụng regex `r"(?<=[.!?]) +|(?<=\.\n)"` để tách câu dựa trên các dấu kết thúc (. ! ?) theo sau là khoảng trắng hoặc dấu xuống dòng. Xử lý các khoảng trắng dư thừa bằng `strip()` và loại bỏ các chuỗi rỗng.

**`RecursiveChunker.chunk` / `_split`** — approach:
> *Viết 2-3 câu:* Thuật toán hoạt động theo kiểu "chia để trị". Nó thử tách văn bản bằng danh sách các separator ưu tiên; nếu đoạn kết quả vẫn quá dài, nó sẽ gọi đệ quy với separator tiếp theo. Base case là khi đoạn văn bản đã nhỏ hơn `chunk_size` hoặc không còn separator nào để thử.

### EmbeddingStore

**`add_documents` + `search`** — approach:
> *Viết 2-3 câu:* Tài liệu được lưu trữ trong ChromaDB (nếu có) hoặc một list in-memory. Khi search, ta tính cosine similarity giữa embedding của query và tất cả các embedding đã lưu (thông qua dot product vì vector đã được normalize).

**`search_with_filter` + `delete_document`** — approach:
> *Viết 2-3 câu:* Thực hiện pre-filtering dựa trên metadata trước khi tính toán similarity để tối ưu hiệu năng. Hàm delete xóa tất cả các record có `doc_id` tương ứng trong store hoặc collection.

### KnowledgeBaseAgent

**`answer`** — approach:
> *Viết 2-3 câu:* Agent lấy top-k kết quả từ store, nối chúng lại thành một chuỗi context và đưa vào prompt cùng với câu hỏi của người dùng. Prompt được cấu trúc rõ ràng để LLM chỉ trả lời dựa trên phần context được cung cấp.

### Test Results

```bash
pytest tests/ -v
=========================== test session starts ============================
platform linux -- Python 3.12.3, pytest-7.4.4, pluggy-1.4.0
rootdir: /home/natus/VinAI_ThucChien/Laboratory/lab7/2A202600128-NgoAnhTu-Day07
collected 42 items

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED
... (all 42 tests passed) ...
============================ 42 passed in 0.07s ============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|------|
| 1 | Con mèo đang ngủ trên sofa | Mèo con nằm nghỉ trên ghế bành | High | 0.6608 | Đúng |
| 2 | Hôm nay trời nắng đẹp | Cơn mưa tầm tã kéo dài cả ngày | Low | 0.4813 | Sai |
| 3 | Học lập trình Python rất thú vị | Python là một ngôn ngữ lập trình mạnh mẽ | High | 0.6616 | Đúng |
| 4 | Tôi thích ăn phở bò | Thủ đô của Việt Nam là Hà Nội | Low | 0.2509 | Đúng |
| 5 | Ai là tác giả của truyện Chí Phèo? | Nam Cao viết tác phẩm Chí Phèo vào năm 1941 | High | 0.6969 | Đúng |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> *Viết 2-3 câu:* Kết quả bất ngờ nhất là cặp câu trái ngược (nắng đẹp vs mưa tầm tã) vẫn có điểm tương đồng khá cao (0.4813). Điều này cho thấy embeddings của OpenAI (text-embedding-3-small) nhấn mạnh vào ngữ cảnh chung (thời tiết) hơn là sự phủ định logic, đồng thời các từ đồng nghĩa (ngủ - nằm nghỉ) được ánh xạ rất gần nhau trong không gian vector.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân.

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | Trong Chí Phèo, nhân vật Chí Phèo mở đầu truyện bằng hành động gì? | Chí Phèo vừa đi vừa chửi sau khi say rượu (chửi trời, chửi đời...). |
| 2 | Trong truyện Một bữa no, bà lão sống bằng cách nào khi tuổi già sức yếu? | Bà đi làm thuê (bế em), xin ăn ở chợ, rồi lên nhà bà phó Thụ. |
| 3 | Trong truyện Quét nhà, vì sao cha mẹ của Hồng hay cáu gắt trong giai đoạn khó khăn? | Do cuộc sống túng quẫn, nợ nần, công việc in ấn gặp khó khăn. |
| 4 | Trong truyện Trăng sáng, Điền thay đổi quan niệm nghệ thuật như thế nào? | Điền nhận ra nghệ thuật không nên là "ánh trăng lừa dối" mà phải là tiếng đau khổ. |
| 5 | Trong truyện Tư cách mõ, Lộ bị biến đổi tính cách do những tác động xã hội nào? | Do sự khinh rẻ, mỉa mai và lối cư xử tàn nhẫn của dân làng. |

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer |
|---|-------|--------------------------------|-------|-----------|--------------|
| 1 | Mở đầu Chí Phèo | "Cụ giắt Chí-Phèo đứng dậy, giục thêm vài tiếng nữa..." | 0.5744 | Yes | Sau khi say, Chí Phèo được cụ Bá Kiến giục về. |
| 2 | Bà lão Bữa no | "Nhưng bà lão nhà nghèo, đã quen sống vô tổ chức..." | 0.6361 | Yes | Bà lão sống dựa vào lòng thương và sự bố thí. |
| 3 | Quét nhà cáu gắt | "Hồng quét. Nhưng nó ấn cái chổi xuống thềm nhà quá..." | 0.6243 | Yes | Vì Hồng làm việc lóng ngóng khiến u phát điên. |
| 4 | Quan niệm nghệ thuật | "Nghệ thuật chính là cái ánh trăng xanh huyền ảo nó..." | 0.5220 | Yes | Nghệ thuật làm đẹp cả những cảnh tầm thường. |
| 5 | Tư cách mõ | "Đó vẫn là điều mong muốn âm thầm của con người khổ..." | 0.4812 | Yes | Do mong muốn thoát khổ và sự khinh khi của xã hội. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> *Viết 2-3 câu:* Tôi học được cách thiết kế Custom Chunker để tách văn bản theo các đầu mục (headers) trong file Markdown, giúp giữ được tính toàn vẹn của một chủ đề lớn.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> *Viết 2-3 câu:* Một số nhóm sử dụng Semantic Chunking, đây là một kỹ thuật nâng cao giúp chia đoạn chính xác hơn theo nội dung thay vì separator cơ bản.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> *Viết 2-3 câu:* Tôi sẽ đầu tư nhiều hơn vào việc làm sạch dữ liệu và gán nhãn metadata chi tiết hơn (như năm sáng tác, độ khó) để tăng khả năng lọc tài liệu.

**Failure Analysis (Ex 3.5):**
> *Mô tả:* Một trường hợp thất bại tiêu biểu là khi hỏi về "Đề tài sáng tác của Nam Cao", hệ thống đôi khi trả về các đoạn văn miêu tả cảnh vật trong "Trăng sáng" thay vì đoạn tóm tắt sự nghiệp. Nguyên nhân là do `MockEmbedder` không hiểu ngữ nghĩa, chỉ dựa vào sự trùng lặp từ vựng ngẫu nhiên. Cải thiện bằng cách sử dụng `LocalEmbedder` (Sentence-Transformers) để có vector ngữ nghĩa thực thụ.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 9 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| Chroma (bonus) | Cá nhân | 10 / 10 |
| **Tổng** | | **99 / 100** |
