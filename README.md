# SERecommender

Huấn luyện bi-encoder `intfloat/multilingual-e5-small` để độ tương đồng cosine giữa hai bài đăng StackOverflow xấp xỉ điểm liên quan do cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) chấm.

## Cài đặt

```bash
pip install -r requirements.txt
```

> **Yêu cầu phần cứng:** Chạy trên dữ liệu thật (~93K bài) cần **GPU** (Colab T4 là đủ cho bước encode pool ở `make_pairs.py` và chấm điểm ở `score_pairs.py`). CPU chỉ phù hợp để chạy thử trên `data/mock_posts.json` (50 bài).

## Quy trình 5 bước

1. **Tạo thứ tự shuffle cố định** (chạy 1 lần và **commit `data/shuffle_order.json` lên git** để cả nhóm dùng chung một thứ tự và ranh giới train/test):
   ```bash
   python prepare_data.py
   ```
2. **Sinh cặp ứng viên theo khoảng `[S, E)`** (chọn khoảng thủ công, có thể chia cho các thành viên nhóm chạy song song trên các khoảng không giao nhau, đảm bảo nằm trọn trong vùng `TRAIN` hoặc `TEST`):
   ```bash
   python make_pairs.py --start 0 --end 30000
   ```
3. **Chấm điểm bằng cross-encoder** (điền logit thô trung bình 2 chiều vào cột `score` của chính file CSV đó):
   ```bash
   python score_pairs.py data/pairs/pairs_0_30000.csv
   ```
   *(Lặp lại bước 2–3 cho các khoảng train khác và 1 khoảng trong vùng `TEST`, ví dụ `[84334, 93704)`.)*
4. **Huấn luyện bi-encoder** từ 1 hoặc nhiều file train CSV đã chấm điểm:
   ```bash
   python train.py --data data/pairs/pairs_0_30000.csv data/pairs/pairs_30000_60000.csv \
                   --eval-data data/pairs/pairs_84334_93704.csv
   ```
5. **Đánh giá Spearman** trên tập TEST (so với baseline chưa fine-tune):
   ```bash
   python evaluate.py --eval-data data/pairs/pairs_84334_93704.csv --attempts attempt_01
   ```

## Cấu trúc dữ liệu

- `data/shuffle_order.json`: hoán vị cố định của `[0..N-1]`, 90% đầu là vùng `train`, 10% cuối là vùng `test`.
- `data/pairs/pairs_{S}_{E}.csv`: gồm 4 cột:
  - `id1`, `id2`: `post_id` (chỉ số dòng 0-based trong file raw).
  - `source`: nguồn sinh cặp (`dense`, `dense_mid`, `tag`, `random`, ghép bằng `+` nếu trùng).
  - `score`: điểm logit thô từ cross-encoder (trống trước khi chạy `score_pairs.py`).
- `data/pairs/pairs_{S}_{E}.meta.json`: metadata vùng, số cặp, trạng thái `scored`.
- `output/attempt_NN/{model, log.json}`: model đã lưu và log các bước train.
