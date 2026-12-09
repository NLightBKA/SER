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
│   ├── make_pairs.py          # Sinh cặp đa nguồn và lưu vào data/labeled.parquet
│   └── score_pairs.py         # Chấm điểm cosine bằng teacher model (BAAI/bge-base-en-v1.5)
└── modeling/                  # Huấn luyện và đánh giá mô hình
    ├── artifacts.py           # Quản lý thư mục output/attempt_NN và log.json
    ├── train.py               # Fine-tune bi-encoder từ data/labeled.parquet
    └── evaluate.py            # Đánh giá Spearman trên tập TEST
```

## Cài đặt

```bash
pip install -r requirements.txt
```

> **Yêu cầu phần cứng:** Chạy trên dữ liệu thật cần **GPU** (Colab T4 là đủ cho bước encode ở `make_pairs` và `score_pairs`, tự động bật FP16 khi có CUDA). CPU chỉ phù hợp để chạy thử trên `data/mock_posts.json` (100 bài).

## Quy trình 5 bước

Chạy từ thư mục gốc dự án bằng `python -m ...`:

1. **Tạo thứ tự shuffle cố định** (chạy 1 lần và **commit `data/shuffle_order.json` lên git** để cả nhóm dùng chung một thứ tự và ranh giới train/test):
   ```bash
   python -m src.dataset.prepare
   ```
2. **Sinh cặp ứng viên** vào 1 file duy nhất `data/labeled.parquet` (mặc định sinh cả vùng `train` và `test`, tự chia lô `--chunk-size 50000` lưu checkpoint sau mỗi lô; có thể truyền `--start S --end E` để chạy từng phần rồi tự gộp vào cùng file):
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
   python -m src.modeling.evaluate --attempts attempt_01
   ```

## Cấu trúc dữ liệu

- `data/unlabeled/documents.parquet`: dữ liệu raw lớn (khi chuyển từ `mock_posts.json` sang data thật).
- `data/shuffle_order.json`: hoán vị cố định của `[0..N-1]`, 90% đầu là vùng `train`, 10% cuối là vùng `test`.
- `data/labeled.parquet`: file duy nhất chứa 5 cột `id1`, `id2`, `source`, `score`, `region` (`"train"` | `"test"`).
- `data/labeled.meta.json`: metadata tổng số cặp, đếm theo vùng/nguồn, trạng thái `scored`.
- `output/attempt_NN/{model, log.json}`: model đã lưu và log các bước train.
