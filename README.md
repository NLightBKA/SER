# SERecommender

Huấn luyện bi-encoder `intfloat/multilingual-e5-small` để độ tương đồng cosine giữa hai bài đăng StackOverflow xấp xỉ điểm liên quan do teacher (`BAAI/bge-base-en-v1.5` hoặc `Qwen/Qwen3-4B-Instruct-2507`) chấm.

## Cấu trúc mã nguồn

```
src/
├── config.py                  # Hằng số và đường dẫn gốc dự án
├── common/                    # Tiện ích nền dùng chung cho cả dataset & modeling
│   ├── posts.py               # Đọc dữ liệu raw/parquet, kiểm tra shuffle_order, chia vùng train/test
│   └── text.py                # Làm sạch HTML, sắp xếp & cắt atom comment theo giới hạn ký tự
├── dataset/                   # Xây dựng và chấm điểm bộ dữ liệu cặp
│   ├── prepare.py             # Tạo data/shuffle_order.json cố định
│   ├── tags.py                # Đếm tag, IDF và tìm ứng viên theo tag hiếm
│   ├── make_pairs.py          # Sinh cặp dense/mid/tag/random/far vào data/labeled/{train,test}.parquet
│   └── score_pairs.py         # Chấm điểm cosine bằng teacher model (bge hoặc qwen có comment)
├── modeling/                  # Huấn luyện mô hình
│   ├── artifacts.py           # Quản lý thư mục output/attempt_NN và log.json
│   └── train.py               # Fine-tune bi-encoder từ data/labeled/train.parquet
└── evaluation/                # Đánh giá Spearman và retrieval
    ├── evaluate.py            # Precision@K, Recall@K, NDCG@K
    ├── metrics.py             # Các hàm metric
    ├── retrieval.py           # BM25, random và dense scoring
    └── spearman.py            # Spearman trên tập TEST
```

Gói `src/evaluation/` chứa đánh giá Spearman và retrieval metrics.

## Cài đặt

```bash
pip install -r requirements.txt
```

> **Yêu cầu phần cứng:** Chạy trên dữ liệu thật cần **GPU** (Colab T4 là đủ cho bước encode ở `make_pairs` và `score_pairs`, tự động bật FP16 khi có CUDA). CPU chỉ phù hợp để chạy thử trên `data/mock_posts.json` (100 bài).

## Quy trình 6 bước

Chạy từ thư mục gốc dự án bằng `python -m ...`:

1. **Tạo thứ tự shuffle cố định** (chạy 1 lần và **commit `data/shuffle_order.json` lên git** để cả nhóm dùng chung một thứ tự và ranh giới train/test):
   ```bash
   python -m src.dataset.prepare
   ```
2. **Sinh cặp ứng viên** tách riêng ngay vào `data/labeled/train.parquet` và `data/labeled/test.parquet` (mặc định thêm 5 ứng viên xa nhất theo cosine E5/query; đổi bằng `--n-far N`, dùng `--n-far 0` để tắt; tự chia lô `--chunk-size 50000` lưu checkpoint sau mỗi lô; có thể truyền `--start S --end E` để chạy từng phần rồi tự gộp vào file vùng tương ứng):
   ```bash
   python -m src.dataset.make_pairs
   ```
3. **Chấm điểm bằng teacher** (`bge` mặc định không comment, hoặc `--teacher qwen` dùng `Qwen/Qwen3-4B-Instruct-2507` chấm cặp **có comment**; chỉ chấm những dòng chưa có `score`, lưu checkpoint vào `data/labeled/{train,test}.parquet`):
   ```bash
   python -m src.dataset.score_pairs --teacher qwen
   ```
4. **Huấn luyện bi-encoder** từ `data/labeled/train.parquet` (tự dùng `data/labeled/test.parquet` làm eval nếu tồn tại; thêm `--balance` nếu muốn cân bằng theo bin điểm, `--fp16` khi chạy GPU, mặc định lưu checkpoint mỗi `1000` step và có thể nối tiếp bằng `--resume attempt_01`):
   ```bash
   python -m src.modeling.train --fp16
   ```
5. **Đánh giá Spearman** trên `data/labeled/test.parquet` (hoặc truyền `--region all` để đánh giá toàn bộ file):
   ```bash
   python -m src.evaluation.spearman --attempts attempt_01
   ```
6. **Đánh giá retrieval** với Precision@K, Recall@K và NDCG@K:
   ```bash
   python -m src.evaluation.evaluate --eval-data data/labeled/test.parquet --region test --k 1 5 10 20 --attempts attempt_02
   ```

   Các baseline gồm BM25 trên title/body, random ranking và E5 gốc; có thể truyền nhiều attempt. Relevant cho Precision/Recall mặc định là teacher score `>= 0.8` (đổi bằng `--relevance-threshold`). NDCG dùng teacher score liên tục làm gain. Evaluation mặc định chạy 1.000 query-bootstrap samples, in percentile CI 95% cho từng metric và paired CI của chênh lệch từng hệ thống so với E5 gốc. Dùng `--bootstrap-samples 0` để tắt; đổi mức CI bằng `--confidence-level`, seed dùng `--seed`. Có thể lưu bảng metric bằng `--output output/retrieval_metrics.csv` và kết quả bootstrap dạng dài bằng `--bootstrap-output output/retrieval_bootstrap.csv`.

   Candidate pool chỉ gồm các pair đã được sinh và gán nhãn trong file test; mỗi pair được coi là hai chiều. Vì vậy Recall@K là recall trên **candidate pool đã gán nhãn**, không phải trên toàn bộ corpus; Recall được lấy trung bình trên query có ít nhất một candidate đạt ngưỡng. Paired bootstrap dùng cùng các query được lấy mẫu cho mọi hệ thống; CI của chênh lệch không chứa 0 cho thấy khác biệt theo bootstrap ở mức CI đã chọn, không phải bằng chứng về chất lượng theo human judgment. Do các query có thể dùng chung bài viết trong candidate graph, CI theo query là xấp xỉ và chưa mô hình hóa hoàn toàn phụ thuộc giữa các query. Random ranking là sanity baseline trên cùng candidate pool; không dùng teacher score làm baseline xếp hạng vì sẽ rò rỉ ground truth.

## Cấu trúc dữ liệu

- `data/unlabeled/documents.parquet`: dữ liệu raw lớn (nếu có thêm `data/unlabeled/comments.parquet` cùng thư mục, loader tự sắp xếp comment theo `score` giảm dần).
- `data/shuffle_order.json`: hoán vị cố định của `[0..N-1]`, 90% đầu là vùng `train`, 10% cuối là vùng `test`.
- `data/labeled/train.parquet`, `data/labeled/test.parquet`: cặp đã tách theo vùng, mỗi file chứa 5 cột `id1`, `id2`, `source`, `score`, `region` (`"train"` | `"test"`), đã shuffle thứ tự dòng.
- `data/labeled/train.meta.json`, `data/labeled/test.meta.json`: metadata tổng số cặp, đếm theo nguồn, trạng thái `scored`, `teacher_model` và `teacher_include_comments`.
- `output/attempt_NN/{model, log.json}`: model đã lưu và log các bước train.
