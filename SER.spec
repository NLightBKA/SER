# SER — Kiến trúc và đặc tả hệ thống

## 1. Tổng quan

SER là pipeline offline để xây dựng bộ dữ liệu cặp bài viết Stack Overflow, huấn luyện bi-encoder tìm bài liên quan và đánh giá mô hình. Hệ thống dùng điểm cosine từ mô hình teacher làm nhãn liên tục; student học cách tạo embedding sao cho cosine giữa hai bài gần với mức liên quan của teacher.

Pipeline chính:

1. Chuẩn hóa dữ liệu bài viết và tạo thứ tự shuffle cố định.
2. Chia bài thành vùng train/test, sau đó sinh cặp ứng viên riêng trong từng vùng.
3. Dùng teacher chấm điểm các cặp.
4. Fine-tune bi-encoder student.
5. Đánh giá tương quan điểm (Spearman) và xếp hạng truy hồi (Precision/Recall/NDCG).

Đây là pipeline huấn luyện và đánh giá; repository hiện không triển khai API hoặc dịch vụ inference production.

## 2. Cấu trúc kiến trúc

### 2.1 Sơ đồ kiến trúc tổng thể

```mermaid
flowchart LR
    RAW["Raw Stack Overflow posts<br/>title, body, comments, tags"] --> COMMON["common<br/>load, normalize, clean text"]
    ORDER["prepare.py<br/>fixed shuffle order"] --> SPLIT{"Split by post IDs<br/>90% train / 10% test"}
    COMMON --> SPLIT

    SPLIT --> TRAIN_POOL["Train pool"]
    SPLIT --> TEST_POOL["Test pool"]
    TRAIN_POOL --> PAIR_TRAIN["make_pairs.py<br/>dense / mid / tag / random / far"]
    TEST_POOL --> PAIR_TEST["make_pairs.py<br/>same candidate sources"]
    PAIR_TRAIN --> PAIRS["Candidate pair table<br/>id1, id2, source, region"]
    PAIR_TEST --> PAIRS
    PAIRS --> TEACHER["score_pairs.py<br/>BGE teacher cosine"]
    TEACHER --> LABELED["labeled.parquet<br/>teacher score attached"]

    LABELED --> TRAINER["modeling/train.py<br/>E5 bi-encoder + cosine loss"]
    TRAINER --> ATTEMPT["output/attempt_NN<br/>model, checkpoints, log"]
    LABELED --> EVAL["evaluation package"]
    ATTEMPT --> EVAL
    EVAL --> RESULTS["Spearman<br/>Precision@K / Recall@K / NDCG@K"]
```

**Diễn giải:** dữ liệu được chuẩn hóa và chia theo post ID trước khi sinh pair. Train/test có pool ứng viên riêng. Teacher bổ sung score vào pair file; student học từ vùng train; package evaluation sử dụng test pair và model artifacts để tạo báo cáo metric.

### 2.2 Sơ đồ luồng xử lý

```mermaid
flowchart TD
    A["Raw posts"] --> B["Normalize fields<br/>clean HTML, truncate text"]
    B --> C["Load/create fixed shuffle order<br/>seed 42 + raw SHA-256"]
    C --> D{"Partition post IDs"}
    D -->|90%| E["Train region"]
    D -->|10%| F["Test region"]

    E --> G["Generate candidates<br/>within train pool"]
    F --> H["Generate candidates<br/>within test pool"]
    G --> I["Canonicalize and deduplicate pairs<br/>merge source labels"]
    H --> I
    I --> J["Teacher embeds unique posts<br/>then scores candidate cosine"]
    J --> K["Labeled pair dataset"]
    K --> L["Train student on train rows<br/>optional balancing"]
    K --> M["Use test rows for evaluation"]
    L --> N["Save attempt model and log"]
    M --> O["Evaluate baseline and attempts"]
    N --> O
    O --> P["Report metrics"]
```

**Luồng ngắn gọn:** `raw → normalize/split → candidate pairs → teacher scores → student training → test evaluation`. Pair test được sinh và chấm riêng; không đưa pair test vào bước cập nhật trọng số student.

### 2.3 Sơ đồ bi-encoder và tín hiệu học

```mermaid
flowchart LR
    A["Post A text"] --> EA["Shared E5 student encoder"]
    B["Post B text"] --> EB["Shared E5 student encoder"]
    EA --> VA["Embedding A"]
    EB --> VB["Embedding B"]
    VA --> COS["Cosine similarity"]
    VB --> COS
    COS --> PRED["Student prediction"]
    LABEL["BGE teacher cosine score<br/>normalized training target"] --> LOSS["CosineSimilarityLoss"]
    PRED --> LOSS
    LOSS --> UPDATE["Update shared encoder weights"]
    UPDATE --> EA
    UPDATE --> EB
```

Hai nhánh dùng chung trọng số student nhưng encode từng bài độc lập. Loss làm cho cosine student gần teacher target; đây là học bắt chước teacher, không phải học từ nhãn người dùng.

### 2.4 Cấu trúc mã nguồn

```text
src/
├── config.py
├── common/
│   ├── posts.py
│   └── text.py
├── dataset/
│   ├── prepare.py
│   ├── tags.py
│   ├── make_pairs.py
│   └── score_pairs.py
├── modeling/
│   ├── artifacts.py
│   └── train.py
└── evaluation/
    ├── spearman.py
    ├── evaluate.py
    ├── metrics.py
    └── retrieval.py
```

- `config.py`: đường dẫn dữ liệu, model ID, seed, giới hạn độ dài, số lượng ứng viên và kích thước batch.
- `common/posts.py`: đọc/chuẩn hóa bài viết và pair file; quản lý thứ tự shuffle, hash dữ liệu và ranh giới vùng.
- `common/text.py`: làm sạch HTML, ghép trường text, cắt từ và thêm prefix cho E5.
- `dataset/`: chia vùng, tạo cặp ứng viên và tạo teacher score.
- `modeling/`: fine-tune student, ghi checkpoint và metadata của từng attempt.
- `evaluation/`: Spearman và retrieval metrics, tách biệt khỏi code train.

## 3. Dữ liệu và tiền xử lý văn bản

### 3.1 Bài viết đầu vào

Mỗi bài được chuẩn hóa thành:

| Trường | Kiểu sau chuẩn hóa | Sử dụng |
|---|---|---|
| `title` | chuỗi | Teacher, student, BM25 |
| `body` | chuỗi | Teacher, student, BM25 |
| `comments` | danh sách chuỗi | Student tùy cấu hình |
| `tags` | danh sách chuỗi | Chọn ứng viên theo tag |

`load_raw_posts()` hỗ trợ JSON, JSONL và Parquet. Giá trị thiếu được chuyển thành chuỗi/danh sách rỗng.

### 3.2 Làm sạch và biểu diễn

- HTML tag được thay bằng khoảng trắng; HTML entity được giải mã; khoảng trắng được chuẩn hóa.
- Text được cắt tối đa 256 từ (`MAX_WORDS`).
- `teacher_text`: `title + body`; không dùng comments hoặc tags.
- `student_text`: `title + body`, thêm comments nếu `include_comments=True`. Mặc định student dùng comments; `--no-comments` tắt chúng.
- Input đưa vào E5 có prefix `query: `.
- Tags chỉ phục vụ sinh ứng viên, không được ghép vào text của teacher/student.

## 4. Chia train/test và chống rò rỉ giữa vùng

`python -m src.dataset.prepare` tạo một hoán vị cố định của các post ID bằng `random.Random(seed)`, mặc định seed `42`. `data/shuffle_order.json` lưu seed, số bài, đường dẫn/hash SHA-256 của raw data và hoán vị.

Với `N` bài:

- `n_test = int(N * 0.1)`.
- `[0, N - n_test)` là train.
- `[N - n_test, N)` là test.

Với snapshot `N = 310,722`, ranh giới là train `[0, 279,650)` và test `[279,650, 310,722)`. End là cận không bao gồm.

Ứng viên của mỗi query chỉ lấy từ pool cùng vùng. Vì vậy pair train không nối sang post test và ngược lại. Khi truyền `--start/--end`, khoảng đó phải nằm trọn trong một vùng.

## 5. Sinh pair ứng viên

`python -m src.dataset.make_pairs` dùng `intfloat/multilingual-e5-small` để encode title/body của toàn pool theo vùng. Embedding được chuẩn hóa; cosine query-pool dùng để lấy dense candidates. Mặc định mỗi query đề xuất:

| Nguồn (`source`) | Số lượng | Cách chọn |
|---|---:|---|
| `dense` | 10 | 10 post có cosine E5 cao nhất, bỏ chính query |
| `dense_mid` | 5 | Lấy ngẫu nhiên trong các hạng `[10, 50)` của dense ranking |
| `tag` | 5 | Candidate chia sẻ rare tag; xếp theo tổng IDF của tag chung |
| `random` | 5 | Chọn ngẫu nhiên trong pool, không lấy chính query |
| `far` | 5 | 5 post có cosine E5 thấp nhất, bỏ chính query |

Ngưỡng rare tag là `df <= max(10, 1% kích thước pool)`; IDF được tính `log(N / df)`. Nguồn `far` lấy bottom-k trên ma trận cosine đã tính cho dense retrieval, không dùng teacher score. Do đó “far” là xa theo E5; teacher vẫn có thể chấm điểm khác.

Các nguồn có thể đề xuất cùng một pair. Pair được khử trùng bằng khóa không thứ tự `(min(id1,id2), max(id1,id2))`; các source trùng được gộp thành chuỗi, ví dụ `dense+far`. Self-pair và pair có text giống hệt nhau bị bỏ. Số lượng cấu hình được lưu trong `labeled.meta.json`.

Với cấu hình mặc định có tối đa 30 lượt đề xuất/query trước khi gộp trùng. Mỗi lần chạy với `--start/--end` encode toàn bộ pool của vùng để sinh pair cho khoảng query đó; nếu chia cùng một vùng thành nhiều lệnh riêng, pool sẽ được encode lại ở từng lệnh.

Pair file có schema:

| Cột | Ý nghĩa |
|---|---|
| `id1`, `id2` | Hai post ID |
| `source` | Nguồn hoặc các nguồn đã đề xuất pair |
| `score` | Teacher score; NaN cho đến khi scoring |
| `region` | `train` hoặc `test` |

Generator lưu checkpoint theo query batch (mặc định 50.000 query). Nếu file đã tồn tại, mặc định nạp và gộp pair cũ; `--overwrite` yêu cầu tạo lại từ đầu. Tham số `--n-far 0` tắt nguồn far.

### Vì sao chọn lọc candidate trước khi teacher chấm điểm?

Với snapshot `N = 310,722`, cách chia hiện tại tạo 279.650 bài train và 31.072 bài test. Nếu xét mọi cặp không thứ tự bên trong hai vùng, số pair có thể có là:

```text
C(279650, 2) + C(31072, 2) = 39,584,640,481 pair
```

Trong khi đó, cấu hình mặc định đề xuất tối đa 30 candidate/query, tức tối đa 9.321.660 lượt đề xuất có hướng trước khi khử trùng; nguồn tag và các pair trùng có thể làm số thực tế thấp hơn. Chọn lọc trước giúp:

- Giữ số pair cần lưu, teacher-score và dùng khi train ở quy mô khả thi.
- Tránh để hàng tỷ cặp hiển nhiên không liên quan lấn át mẫu hữu ích.
- Kết hợp nhiều loại tín hiệu: cặp gần, cặp trung bình, cùng tag, ngẫu nhiên và xa.

**Giới hạn quan trọng:** lựa chọn này không biến bước dense search hiện tại thành ANN. `make_pairs` vẫn tính cosine E5 giữa query chunk và toàn bộ pool cùng vùng để tìm top-k/bottom-k; phép nhân ma trận vẫn có quy mô bậc hai theo kích thước vùng. Chọn candidate làm giảm số pair được giữ lại, teacher chấm và train, chứ không loại bỏ toàn bộ chi phí tính cosine E5. Chạy nhiều lệnh `--start/--end` riêng còn encode lại pool mỗi lần.

Teacher hiện là embedding model, không phải cross-encoder: `score_pairs` cache embedding theo post ID trong một lần chạy rồi tính cosine cho từng pair. Dù vậy, nếu giữ mọi cặp thì vẫn phải tạo hàng chục tỷ score và row dữ liệu. Vì vậy prefilter giảm chi phí pair-level scoring, lưu trữ và huấn luyện; nó không có nghĩa teacher phải inference độc lập hai lần cho từng pair.

## 6. Teacher scoring

`python -m src.dataset.score_pairs` dùng `BAAI/bge-base-en-v1.5` làm teacher embedding model:

1. Chỉ lấy các row chưa có `score` (trừ khi dùng `--force`).
2. Encode riêng từng post theo `teacher_text` (title/body), chuẩn hóa embedding.
3. Tính cosine similarity cho từng pair; đây là nhãn liên tục của pair.
4. Ghi checkpoint trực tiếp vào pair file theo batch (mặc định 100.000 pair) và cập nhật metadata.

Teacher dùng `max_seq_length=512`; text đầu vào đã được giới hạn tối đa 256 từ. Nếu có CUDA, model được chuyển sang half precision. `score_pairs` không dùng comments.

## 7. Huấn luyện student

### 7.1 Dữ liệu và nhãn

`python -m src.modeling.train` mặc định đọc `data/labeled.parquet`:

- `region == "train"` tạo train dataset.
- `region == "test"` tạo eval dataset nếu có pair test.
- Pair được dedupe không phân biệt thứ tự ID.
- Row chưa có teacher score gây lỗi; cần chạy `score_pairs` trước.

Chế độ label mặc định là `rank`: teacher score được đổi thành empirical rank/quantile dựa trên score của train set. Các lựa chọn khác là `sigmoid` và `minmax`. `--balance` chia score thành 5 bin theo khoảng giá trị đều nhau và undersample các bin lớn hơn median số lượng bin không rỗng; không upsample bin nhỏ và không thay đổi test set.

### 7.2 Model, loss và mặc định

- Base/student: `intfloat/multilingual-e5-small`.
- Kiến trúc: bi-encoder; mỗi bài được encode riêng, độ tương đồng pair là cosine.
- Loss: `CosineSimilarityLoss`.
- Input student tối đa 256 tokens (`MAX_SEQ_LENGTH`).
- Mặc định: 3 epochs, batch size 32, learning rate `2e-5`, warmup ratio `0.1`, seed 42.
- Logging mỗi 50 steps; checkpoint mỗi 1.000 steps (hoặc theo epoch nếu `--save-steps 0`).
- `--fp16` bật mixed precision; `--no-comments` huấn luyện chỉ trên title/body.

Mỗi lần train mới tạo `output/attempt_NN/`; `--resume` dùng để tiếp tục checkpoint. Model lưu tại `model/`, checkpoint tại `checkpoints/`, thông số và training log tại `log.json`. Log ghi cấu hình như base model, số pair, label mode, `include_comments`, seed và các entry loss/eval loss.

## 8. Đánh giá

### 8.1 Spearman

`python -m src.evaluation.spearman` encode các post xuất hiện trong tập pair, tính cosine student cho từng pair rồi tính Spearman rho giữa cosine đó và teacher score. Mặc định đánh giá `region=test`; có thể chọn `train`, `all`, file khác hoặc nhiều attempt. Baseline là E5 gốc; từng attempt đọc `include_comments` từ `log.json` (mặc định true nếu không có log).

Spearman đo mức tương quan thứ hạng với teacher, không phải accuracy và cũng không phải Recall toàn corpus.

### 8.2 Retrieval

`python -m src.evaluation.evaluate` đánh giá các hệ thống trên cùng candidate pool:

- BM25 title/body (tham số mặc định `k1=1.5`, `b=0.75`).
- Random ranking có seed cố định.
- E5 gốc.
- Các fine-tuned attempt tùy `--attempts`.

Candidate graph được dựng từ pair rows của vùng đã chọn; mỗi pair được coi là hai chiều. Mỗi query chỉ xếp hạng các candidate đã có trong file pair. Relevant nhị phân cho Precision/Recall mặc định là teacher score `>= 0.8`. NDCG dùng teacher score liên tục trực tiếp làm gain.

- `Precision@K`: số relevant trong top K chia cho K.
- `Recall@K`: số relevant top K chia tổng relevant đã quan sát của query; macro-average chỉ trên query có ít nhất một relevant candidate.
- `NDCG@K`: DCG của ranking / IDCG, macro-average trên các query.

Mặc định evaluator chạy 1.000 query-bootstrap samples và báo percentile CI 95% cho từng metric. Các query được lấy mẫu cùng nhau cho mọi hệ thống; paired CI của chênh lệch được tính theo `metric(system) - metric(E5 base)`. Có thể chỉnh bằng `--bootstrap-samples`, `--confidence-level`, `--seed`; đặt `--bootstrap-samples 0` để tắt. `--bootstrap-output` lưu CI và chênh lệch dạng CSV dài. Nếu CI của chênh lệch không chứa 0, kết quả hỗ trợ có khác biệt theo bootstrap ở mức CI đã chọn; không đồng nghĩa với human significance hay chất lượng production.

Bootstrap lấy query làm đơn vị lấy mẫu. Do candidate graph đối xứng, một bài viết có thể vừa là query vừa là candidate ở query khác; vì thế CI này là xấp xỉ và chưa mô hình hóa hoàn toàn sự phụ thuộc do bài viết dùng chung. Recall CI chỉ resample các query có ít nhất một relevant candidate, phù hợp với định nghĩa macro Recall hiện tại; nếu không có query relevant thì Recall CI không xác định.

**Giới hạn diễn giải:** Recall ở đây là recall trong candidate pool đã sinh và được gán nhãn, không phải recall trên toàn bộ 310K bài. Pair chưa được sinh không có ground truth trong file này. Random là sanity baseline trên đúng candidate pool; xếp hạng theo teacher score sẽ rò rỉ nhãn.

## 9. Giới hạn và cách diễn giải kết quả

1. **Teacher score là pseudo-label, không phải đánh giá của con người.** Student được tối ưu để bắt chước cosine của `BAAI/bge-base-en-v1.5`; Spearman cao chỉ cho thấy agreement với teacher, không chứng minh kết quả tìm kiếm hữu ích hơn với người dùng.
2. **Candidate sampling tạo sampling bias.** Pair chưa được sinh không có score. Candidate set phụ thuộc E5, tag, random và far; pair relevant bị bỏ sót ở bước này sẽ không thể được teacher gán nhãn hay xuất hiện trong train/evaluation.
3. **Nguồn `far` chỉ xa theo E5.** Một pair bottom-k của E5 có thể vẫn được teacher đánh giá liên quan; ngược lại, top-k E5 không bảo đảm teacher score cao. Teacher scoring mới là nguồn `score`.
4. **Retrieval metrics không đo trên toàn corpus.** Mỗi query chỉ xếp hạng các post đã nối với nó trong pair file, và pair được coi là hai chiều. Recall@K vì thế là recall trong candidate graph đã gán nhãn, không phải recall trên tất cả post trong pool.
5. **Ngưỡng binary relevance là lựa chọn cấu hình.** `score >= 0.8` là ngưỡng mặc định cho Precision/Recall, không phải ngưỡng đã được hiệu chuẩn với human judgment. NDCG dùng teacher score liên tục. Trong snapshot test `labeled1.parquet` đã kiểm tra, chỉ 11.946/30.792 query có ít nhất một candidate đạt 0.8; Recall macro chỉ tính trên các query đó, còn Precision/NDCG tính trên các query có candidate.
6. **Train/test không phải split theo thời gian.** Bài viết được shuffle ngẫu nhiên theo seed và tách theo post ID; pair train/test không nối chéo vùng, nhưng code không loại trùng nội dung toàn cục hoặc kiểm tra near-duplicate giữa hai vùng. Kết quả không tự chứng minh khả năng tổng quát hóa sang bài viết tương lai.
7. **Teacher và student có thể dùng đầu vào khác nhau.** Teacher chấm title/body; student mặc định có thể dùng comments. Attempt ghi `include_comments` trong log và evaluator đọc lại cấu hình đó. Chênh lệch này có thể tác động đến agreement.
8. **BM25 là baseline lexical đơn giản.** Triển khai dùng token regex trên title/body, không stemming hay phân tích ngôn ngữ chuyên biệt; kết quả phản ánh cấu hình này, không đại diện cho mọi biến thể BM25.
9. **Score distribution không đồng đều.** Sinh candidate theo các nguồn heuristic không tạo phân phối score đều; `--balance` chỉ undersample bin train lớn, không sinh thêm ví dụ cho các vùng score hiếm và không áp dụng lên test.

## 10. Artifact và file đầu ra

- `data/shuffle_order.json`: seed, hash raw data và thứ tự split.
- `data/labeled.parquet`: pair và teacher score.
- `data/labeled.meta.json`: số pair theo vùng/source, số đã score và thống kê score.
- `output/attempt_NN/model/`: model fine-tuned.
- `output/attempt_NN/checkpoints/`: checkpoint huấn luyện.
- `output/attempt_NN/log.json`: cấu hình và training log.
- Retrieval có thể xuất bảng CSV bằng `--output`.

## 11. Các lệnh chạy tham khảo

Chạy từ thư mục gốc repository; trong Jupyter/Colab thêm `!` trước mỗi lệnh.

```bash
# Chuẩn bị split (chạy một lần)
python -m src.dataset.prepare

# Sinh pair; mặc định có 5 far/query
python -m src.dataset.make_pairs --n-far 5

# Chấm các pair chưa có teacher score
python -m src.dataset.score_pairs

# Train attempt mới (ví dụ chỉ dùng title/body, cân bằng train set)
python -m src.modeling.train --no-comments --balance --fp16

# Spearman baseline và nhiều attempt
python -m src.evaluation.spearman --eval-data data/labeled.parquet --region test --attempts attempt_01 attempt_02

# Retrieval metrics trên candidate pool test
python -m src.evaluation.evaluate --eval-data data/labeled.parquet --region test --k 1 5 10 20 --relevance-threshold 0.8 --attempts attempt_01 attempt_02 --output output/retrieval_metrics.csv
```
