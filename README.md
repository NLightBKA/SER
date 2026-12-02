# SERecommender

Huấn luyện bi-encoder `intfloat/multilingual-e5-small` để độ tương đồng cosine giữa hai bài đăng StackOverflow xấp xỉ điểm liên quan do teacher (`BAAI/bge-large-en-v1.5`) chấm.

## Cấu trúc mã nguồn

```
src/
├── config.py                  # Hằng số và đường dẫn gốc dự án
├── common/                    # Tiện ích nền dùng chung cho cả dataset & modeling
│   ├── posts.py               # Đọc dữ liệu raw, kiểm tra shuffle_order, chia vùng train/test
│   └── text.py                # Làm sạch HTML, cắt từ, teacher_text / student_text / prefix
├── dataset/                   # Xây dựng và chấm điểm bộ dữ liệu cặp
│   ├── prepare.py             # Tạo data/shuffle_order.json cố định
│   ├── tags.py                # Đếm tag, IDF và tìm ứng viên theo tag hiếm
│   ├── make_pairs.py          # Sinh cặp đa nguồn cho khoảng [S, E)
│   └── score_pairs.py         # Chấm điểm cosine bằng teacher model (BAAI/bge-large-en-v1.5)
└── modeling/                  # Huấn luyện và đánh giá mô hình
    ├── artifacts.py           # Quản lý thư mục output/attempt_NN và log.json
    ├── train.py               # Fine-tune bi-encoder từ file pairs CSV đã chấm điểm
    └── evaluate.py            # Đánh giá Spearman trên tập TEST
```

## Cài đặt

```bash
pip install -r requirements.txt
```

> **Yêu cầu phần cứng:** Chạy trên dữ liệu thật (~93K bài) cần **GPU** (Colab T4 là đủ cho bước encode pool ở `make_pairs` và chấm điểm ở `score_pairs`). CPU chỉ phù hợp để chạy thử trên `data/mock_posts.json` (50 bài).

## Quy trình 5 bước

Chạy từ thư mục gốc dự án bằng `python -m ...`:

1. **Tạo thứ tự shuffle cố định** (chạy 1 lần và **commit `data/shuffle_order.json` lên git** để cả nhóm dùng chung một thứ tự và ranh giới train/test):
   ```bash
   python -m src.dataset.prepare
   ```
2. **Sinh cặp ứng viên theo khoảng `[S, E)`** (chọn khoảng thủ công, có thể chia cho các thành viên nhóm chạy song song trên các khoảng không giao nhau, đảm bảo nằm trọn trong vùng `TRAIN` hoặc `TEST`):
   ```bash
   python -m src.dataset.make_pairs --start 0 --end 30000
   ```
3. **Chấm điểm bằng teacher (`BAAI/bge-large-en-v1.5`)** (điền điểm cosine vào cột `score` của chính file CSV đó):
   ```bash
   python -m src.dataset.score_pairs data/pairs/pairs_0_30000.csv
   ```
   *(Lặp lại bước 2–3 cho các khoảng train khác và 1 khoảng trong vùng `TEST`, ví dụ `[84334, 93704)`.)*
4. **Huấn luyện bi-encoder** từ 1 hoặc nhiều file train CSV đã chấm điểm:
   ```bash
   python -m src.modeling.train --data data/pairs/pairs_0_30000.csv data/pairs/pairs_30000_60000.csv \
                                --eval-data data/pairs/pairs_84334_93704.csv
   ```
5. **Đánh giá Spearman** trên tập TEST (so với baseline chưa fine-tune):
   ```bash
   python -m src.modeling.evaluate --eval-data data/pairs/pairs_84334_93704.csv --attempts attempt_01
   ```

## Cấu trúc dữ liệu

- `data/shuffle_order.json`: hoán vị cố định của `[0..N-1]`, 90% đầu là vùng `train`, 10% cuối là vùng `test`.
- `data/pairs/pairs_{S}_{E}.csv`: gồm 4 cột `id1`, `id2`, `source`, `score` (`score` trống trước khi chạy `score_pairs`).
- `data/pairs/pairs_{S}_{E}.meta.json`: metadata vùng, số cặp, trạng thái `scored`.
- `output/attempt_NN/{model, log.json}`: model đã lưu và log các bước train.
