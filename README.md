# SERecommender

Huấn luyện bi-encoder `intfloat/multilingual-e5-small` để độ tương đồng cosine giữa hai bài đăng StackOverflow xấp xỉ điểm liên quan do teacher (`BAAI/bge-base-en-v1.5`) chấm.

## Cấu trúc mã nguồn

```
src/
├── config.py                  # Hằng số và đường dẫn gốc dự án
├── common/                    # Tiện ích nền dùng chung cho cả dataset & modeling
│   ├── posts.py               # Đọc dữ liệu raw/parquet, kiểm tra shuffle_order, chia vùng train/test
│   └── text.py                # Làm sạch HTML, cắt từ, teacher_text / student_text / prefix
├── dataset/                   # Xây dựng và chấm điểm bộ dữ liệu cặp
│   ├── prepare.py             # Tạo data/shuffle_order.json cố định
│   ├── tags.py                # Đếm tag, IDF và tìm ứng viên theo tag hiếm
│   ├── make_pairs.py          # Sinh cặp dense/mid/tag/random/far
│   └── score_pairs.py         # Chấm điểm cosine bằng teacher model (BAAI/bge-base-en-v1.5)
├── modeling/                  # Huấn luyện mô hình
│   ├── artifacts.py           # Quản lý thư mục output/attempt_NN và log.json
│   └── train.py               # Fine-tune bi-encoder từ data/labeled.parquet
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
2. **Sinh cặp ứng viên** vào 1 file duy nhất `data/labeled.parquet` (thêm mặc định 5 ứng viên xa nhất theo cosine E5/query; đổi bằng `--n-far N`, dùng `--n-far 0` để tắt; tự chia lô `--chunk-size 50000` lưu checkpoint sau mỗi lô; có thể truyền `--start S --end E` để chạy từng phần rồi tự gộp vào cùng file):
   ```bash
   python -m src.dataset.make_pairs
   ```
3. **Chấm điểm bằng teacher (`BAAI/bge-base-en-v1.5`)** (chỉ chấm những dòng chưa có `score`, tự chia lô `--chunk-size 100000` lưu checkpoint trực tiếp vào `data/labeled.parquet`):
   ```bash
   python -m src.dataset.score_pairs
   ```
4. **Huấn luyện bi-encoder** từ `data/labeled.parquet` (tự tách `region == "train"` để train và `region == "test"` để eval; thêm `--balance` nếu muốn cân bằng theo bin điểm, `--fp16` khi chạy GPU, mặc định lưu checkpoint mỗi `1000` step và có thể nối tiếp bằng `--resume attempt_01`):
   ```bash
   python -m src.modeling.train --fp16
   ```
5. **Đánh giá Spearman** trên tập TEST (hoặc truyền `--region all` để đánh giá toàn bộ):
   ```bash
   python -m src.evaluation.spearman --attempts attempt_01
   ```
6. **Đánh giá retrieval** với Precision@K, Recall@K và NDCG@K:
   ```bash
   python -m src.evaluation.evaluate --eval-data data/labeled1.parquet --region test --k 1 5 10 20 --attempts attempt_02
   ```

   Các baseline gồm BM25 trên title/body, random ranking và E5 gốc; có thể truyền nhiều attempt. Relevant cho Precision/Recall mặc định là teacher score `>= 0.8` (đổi bằng `--relevance-threshold`). NDCG dùng teacher score liên tục làm gain. Có thể lưu bảng kết quả bằng `--output output/retrieval_metrics.csv`.

   Candidate pool chỉ gồm các pair đã được sinh và gán nhãn trong file test; mỗi pair được coi là hai chiều. Vì vậy Recall@K là recall trên **candidate pool đã gán nhãn**, không phải trên toàn bộ corpus; Recall được lấy trung bình trên query có ít nhất một candidate đạt ngưỡng. Random ranking là sanity baseline trên cùng candidate pool; không dùng teacher score làm baseline xếp hạng vì sẽ rò rỉ ground truth.

## Cấu trúc dữ liệu

- `data/unlabeled/documents.parquet`: dữ liệu raw lớn (khi chuyển từ `mock_posts.json` sang data thật).
- `data/shuffle_order.json`: hoán vị cố định của `[0..N-1]`, 90% đầu là vùng `train`, 10% cuối là vùng `test`.
- `data/labeled.parquet`: file duy nhất chứa 5 cột `id1`, `id2`, `source`, `score`, `region` (`"train"` | `"test"`).
- `data/labeled.meta.json`: metadata tổng số cặp, đếm theo vùng/nguồn, trạng thái `scored`.
- `output/attempt_NN/{model, log.json}`: model đã lưu và log các bước train.
