# SERecommender — Architecture & Model Spec (v2)

Tài liệu này thay thế spec dùng nhãn tag-IDF và bản dùng BM25 trên title+tags. Thay đổi chính: **BM25 chạy trên title+body**, **nhãn do cross-encoder cung cấp**, và có **hai biến thể input (A/B) dùng chung một bộ nhãn**.

## 1. Bài toán

### 1.1 Dữ liệu

Corpus P gồm N = 93 704 bài đăng StackOverflow. Mỗi bài p\_i = (title\_i, body\_i, comments\_i, tags\_i).

### 1.2 Mục tiêu học

Học bi-encoder f\_θ: văn bản → vector 384 chiều sao cho cos(f(p\_i), f(p\_j)) xấp xỉ RelScore(p\_i, p\_j), trong đó RelScore là điểm liên quan do cross-encoder (teacher) cung cấp.

### 1.3 Tác vụ Top-K

Với bài truy vấn q, trả về K bài có cosine gần nhất với f(q) trong corpus (FAISS).

### 1.4 Thay đổi so với bản cũ

| Hạng mục | Bản cũ | Bản v2 |
| --- | --- | --- |
| Nhãn | tag-IDF (hoặc CE trên title+tags) | Cross-encoder trên title+body |
| BM25 index | title+tags, chỉ 5000 bài mẫu | title+body đã làm sạch, toàn bộ train pool |
| Candidate | chỉ BM25 | BM25 + dense + tag hiếm + duplicate/linked + random |
| Eval | eval\_loss trên nhãn teacher | Recall@K/NDCG@K trên duplicate/linked (độc lập) + Spearman phụ |
| Input student | cố định | Hai biến thể A/B so sánh với nhau |



## 2. Pipeline sinh nhãn (Teacher)

Chạy offline một lần. Một bộ cặp và một bộ nhãn dùng chung cho cả hai biến thể student.

### 2.1 Tiền xử lý văn bản

- Làm sạch body: bỏ hoặc rút gọn code block, stack trace, boilerplate.
- Strip URL và ID bài (đặc biệt link tới bài khác) khỏi **mọi** text, cả hai biến thể.
- Cắt token theo quy tắc cố định cho mọi cặp (ví dụ title + 300-400 token đầu của body).
- **Comments không dùng** ở bước sinh candidate và chấm nhãn, để không thiên vị biến thể B.

### 2.2 Chia tập theo bài

- Chia 80/20 theo **bài** (không theo cặp): train pool và eval pool.
- Cặp train chỉ gồm bài trong train pool. Eval retrieval vẫn search trên toàn corpus 93K để có nhiễu thật, chỉ cần query và positive nằm trong eval pool.
- Cặp duplicate/linked dùng để eval không được lọt vào train theo bất kỳ chiều nào.

### 2.3 Stage 1 — Sinh candidate

Chọn khoảng 10–20K bài làm query từ train pool. Index (BM25 và dense) trên **toàn bộ train pool** (khoảng 75K bài), không chỉ trên bài query.

| Nguồn | Số cặp/query | Vai trò |
| --- | --- | --- |
| BM25 trên title+body (đã làm sạch) | \~10 | Khớp từ khóa, bắt token hiếm như tên thư viện (`pyshark`) |
| Dense top-k từ base e5 (title+body) | \~10 | Cặp cùng nghĩa khác từ |
| Chung tag hiếm (df dưới \~1% corpus) | \~5 | Phủ cặp cùng sub-topic; **chỉ bổ sung candidate** |
| Duplicate/linked trong train pool | tất cả | Positive thật |
| Random | \~5–8 | Negative dễ, nhãn ≈ 0 |

Tổng khoảng 25–35 cặp/query, vài trăm nghìn cặp sau khi gộp.

Gộp xong: dedupe theo cặp không thứ tự ((i,j) = (j,i)), bỏ self-pair, bỏ cặp text gần như giống hệt (repost/template).

### 2.4 Stage 2 — Chấm bằng cross-encoder

- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (chạy local).
- Input: `title + body` của hai bài (cùng quy tắc cắt token).
- Chấm **hai chiều** (A,B) và (B,A), lấy trung bình, vì model được train bất đối xứng (query → passage).
- Chạy **một lần**, không chạy lại theo biến thể.

Ghi chú: `ms-marco` train cho bài toán query–passage, không phải bài–bài, nên có mismatch. Nếu có dữ liệu duplicate pairs thì cân nhắc fine-tune CE trên đó (xem mục 7).

### 2.5 Hậu xử lý nhãn

1. Rank-normalize điểm CE về \[0, 1\] để nhãn không dồn ở hai đầu.
2. Vẽ histogram. Nếu lệch, lấy mẫu phân tầng theo bin (ví dụ khoảng 30% cao / 40% giữa / 30% thấp).
3. Đọc thủ công khoảng 50 cặp ở vùng giữa để đánh giá độ nhiễu của teacher.
4. Tag chỉ được dùng **một chiều**: chung tag hiếm là bằng chứng positive bổ sung. Không dùng "thiếu tag chung" để loại cặp có CE cao.
5. Với MNRL: có thể bỏ hẳn vùng giữa mơ hồ, chỉ giữ positive (nhãn cao) và negative (nhãn thấp).

### 2.6 Hard negative

- Lấy từ rank 10–50 của dense retrieval nhưng yêu cầu CE thấp **và** không chung tag hiếm.
- Bỏ cặp rank cao mà CE cũng cao (nhiều khả năng là false negative).
- Khoảng 1–3 hard negative mỗi anchor.

### 2.7 Dataset đầu ra

Một bộ cặp, một bộ nhãn, lưu JSONL kèm ID bài:

```jsonl
{"id1": 123, "id2": 456, "label": 0.87}
```

Sau đó build khi thật sự train **chỉ ở cột text**:

- Text A: `title. body`
- Text B: `title. body comment1 comment2 ...`

## 3. Kiến trúc Student (Bi-Encoder)

```
Input text (variant A hoặc B)
   |
   v
intfloat/multilingual-e5-small
(Tokenizer SentencePiece -> Transformer 12 tầng, hidden 384)
   |
   v
Mean pooling (bỏ padding) -> L2-norm
   |
   v
f(p) trong R^384
```

### 3.1 Base model

| Thuộc tính | Giá trị |
| --- | --- |
| Architecture | Transformer Encoder (BERT-style) |
| Hidden / heads / layers | 384 / 12 / 12 |
| Parameters | \~118M |
| Vocab | SentencePiece, 250k token |
| Ngôn ngữ | 100+ |

E5 yêu cầu prefix: dùng `"query: "` hoặc `"passage: "` thống nhất cho mọi input (bài–bài nên dùng cùng một prefix cho cả hai phía).

### 3.2 Hai biến thể input

|  | Variant A | Variant B |
| --- | --- | --- |
| Text | title + body | title + body + comments |
| Ưu điểm | Tập trung vào vấn đề, ít nhiễu | Có thêm ngữ cảnh giải pháp từ cộng đồng |
| Nhược điểm | Bỏ sót ngữ cảnh từ comments | Comments ngắn/lạc đề gây nhiễu; dài hơn, nguy cơ bị cắt |

Hai biến thể train độc lập (mỗi cái một `attempt_NN`), cùng nhãn, cùng hyperparameter, cùng test set.

**Vì sao so sánh công bằng:** teacher chỉ đọc title+body, mà cả A và B đều chứa đủ thông tin này. Chênh lệch (nếu có) đến từ phần comments mà B thêm vào. Lưu ý teacher vẫn hơi thiên về A (input giống hệt), nên khi hai eval mâu thuẫn thì **tin eval độc lập (duplicate/linked)**.

## 4. Mục tiêu huấn luyện

### 4.1 Loss

Baseline: `CosineSimilarityLoss` (MSE giữa cosine và nhãn CE), để khớp với spec cũ và có mốc so sánh.

Đề xuất thử sau baseline, vì bài toán là xếp hạng chứ không cần khớp giá trị tuyệt đối:

- `MultipleNegativesRankingLoss`: positive là cặp nhãn cao (và duplicate/linked), in-batch negatives miễn phí, thêm hard negative khi có.
- `MarginMSELoss`: dùng chênh lệch điểm CE giữa positive và negative.

Các loss dạng contrastive cần batch lớn hơn 8 (ví dụ 32–128) nếu GPU cho phép.

### 4.2 Hyperparameters (khởi điểm)

| Tham số | Giá trị |
| --- | --- |
| Epochs | 3–5 |
| Batch size | 8 (CosineSimilarityLoss); lớn hơn cho MNRL |
| Learning rate | 2e-5 |
| Warmup ratio | 0.1 |
| Optimizer | AdamW |
| FP16 | Tắt (bật nếu GPU hỗ trợ và ổn định) |

## 5. Inference

```
Offline (1 lần):
  Encode toàn bộ 93K bài -> ma trận 93K x 384 -> FAISS index

Online (mỗi request):
  Encode bài truy vấn -> FAISS top-100 -> (tuỳ chọn) rerank bằng CE -> (tuỳ chọn) MMR -> Top-K
```

- Cross-encoder trực tiếp trên 93K bài mất cỡ hàng giờ mỗi query; bi-encoder + FAISS chỉ vài ms.
- Rerank bằng CE chỉ trên top 50–100 ứng viên.
- MMR (lambda khoảng 0.6–0.8) để tránh trả về các bài na ná nhau.

## 6. Đánh giá

| Loại | Nguồn | Metric | Mục đích |
| --- | --- | --- | --- |
| Chính | Duplicate/linked pairs trong eval pool (ưu tiên duplicate > linked > related sidebar) | Recall@K, MRR, NDCG@K | So sánh A vs B, độc lập với teacher và tag |
| Phụ | Mẫu cặp có nhãn CE trong eval pool | Spearman, eval\_loss | Student giống teacher cỡ nào |
| Thủ công | 50–100 bài tự gán nhãn | Precision@K | Kiểm tra cảm tính |

Lưu ý:

- Search trên toàn corpus 93K, không lọc corpus theo bài có related.
- Recall tuyệt đối sẽ thấp (bài liên quan nhưng chưa ai link vẫn bị tính sai): chỉ dùng để so sánh tương đối giữa các variant.
- **Chống leakage:** comments/body thường chứa link hoặc ID của bài related. Phải strip URL và ID khỏi text của cả hai biến thể trước khi encode.
- Nguồn dữ liệu: bảng `PostLinks` trong SO dump nếu chưa có trong parquet.

## 7. Pipeline tổng quan

```
documents.parquet (N = 93 704)
  -> làm sạch text, strip URL/ID
  -> chia train pool 80% / eval pool 20% (theo bài)
  -> chọn 10-20K bài query từ train pool
  -> candidate: BM25(title+body) + dense e5 + tag hiếm + duplicate/linked + random
  -> gộp, dedupe, bỏ self-pair và cặp gần trùng
  -> Cross-encoder 2 chiều (title+body) -> rank-normalize
  -> histogram, lấy mẫu cân bằng, đọc kiểm tra thủ công
  -> bộ cặp + nhãn duy nhất
       |-> Dataset A (title+body)
       |-> Dataset B (title+body+comments)
  -> huấn luyện hai student độc lập
  -> encode corpus -> FAISS
  -> eval: Recall@K / NDCG@K trên duplicate/linked
```

## 8. Hạn chế và bước tiếp theo

| Vấn đề | Mô tả | Hướng cải thiện |
| --- | --- | --- |
| CE mismatch | `ms-marco` train cho query–passage, không phải bài–bài | Fine-tune CE trên duplicate pairs, hoặc dùng CE/embedding mạnh hơn làm teacher |
| Cắt token | Body dài (code) bị cắt, mất thông tin | Làm sạch code, thử cắt thông minh hơn |
| Teacher hơi thiên về A | Teacher không thấy comments | Luôn đối chiếu với eval duplicate/linked |
| Coverage của duplicate/linked | Thưa và lệch về bài phổ biến | Bổ sung tập gán nhãn tay |
| Không có tag trong input | Student không thấy tag | Thử biến thể thêm tag vào text (khi đó không dùng tag trong nhãn) |
| Corpus tĩnh | Phải encode lại khi có bài mới | FAISS incremental index |
| Rerank/diversity | Chưa dùng ở inference | CE rerank top-100, rồi MMR |

Thứ tự ưu tiên khi triển khai: (1) random negatives và tập eval độc lập, (2) sinh candidate đa nguồn, (3) chấm CE hai chiều, (4) baseline MSE rồi thử MNRL.
