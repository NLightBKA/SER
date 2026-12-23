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
│   ├── make_pairs.py          # Sinh cặp dense/mid/tag/random/far vào data/unlabeled/dataset_<id>/{train,test}.parquet
│   └── score_pairs.py         # Chấm điểm bằng teacher (bge hoặc qwen có comment), lưu sang data/labeled/dataset_<id>/
├── modeling/                  # Huấn luyện mô hình
│   ├── artifacts.py           # Quản lý thư mục output/attempt_NN và log.json
│   └── train.py               # Fine-tune bi-encoder từ data/labeled/dataset_<id>/train.parquet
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
2. **Sinh cặp ứng viên** — mỗi lần chạy sẽ tự tạo thư mục mới `data/unlabeled/dataset_<id>/` gồm `train.parquet` và `test.parquet` (mặc định thêm 5 ứng viên xa nhất theo cosine E5/query; đổi bằng `--n-far N`, dùng `--n-far 0` để tắt; tự chia lô `--chunk-size 50000` lưu checkpoint sau mỗi lô; truyền `--dataset dataset_01` nếu muốn ghi tiếp/gộp thêm vào dataset có sẵn):
   ```bash
   python -m src.dataset.make_pairs
   ```
3. **Chấm điểm bằng teacher** (`bge` mặc định không comment, hoặc `--teacher qwen` dùng `Qwen/Qwen3-4B-Instruct-2507` chấm cặp **có comment**; đọc từ `data/unlabeled/dataset_<id>/` và lưu kết quả vào thư mục tương ứng `data/labeled/dataset_<id>/`; mặc định chọn dataset mới nhất, có thể truyền `--dataset dataset_01`):
   ```bash
   python -m src.dataset.score_pairs --teacher qwen
   ```
4. **Huấn luyện bi-encoder** từ `data/labeled/dataset_<id>/train.parquet` (mặc định chọn dataset mới nhất, hoặc truyền `--dataset dataset_01`; tự dùng `test.parquet` cùng dataset làm eval nếu tồn tại; thêm `--balance` nếu muốn cân bằng theo bin điểm, `--fp16` khi chạy GPU):
   ```bash
   python -m src.modeling.train --fp16
   ```
   Có thể chỉ định base model bằng `--base-model`:
   ```bash
   python -m src.modeling.train --base-model sentence-transformers/all-MiniLM-L6-v2 --fp16
   ```
   Dùng `--attempt-name` để đặt tên thư mục trong `output/` (thư mục chưa tồn tại):
   ```bash
   python -m src.modeling.train --attempt-name e5-exp-01 --fp16
   ```
5. **Đánh giá Spearman** trên `data/labeled/dataset_<id>/test.parquet` (mặc định chọn dataset mới nhất, hoặc truyền `--dataset` / `--eval-data`):
   ```bash
   python -m src.evaluation.spearman --attempts attempt_01
   ```
6. **Đánh giá retrieval** với Precision@K, Recall@K và NDCG@K:
   ```bash
   python -m src.evaluation.evaluate --region test --k 1 5 10 20 --attempts attempt_02
   ```

   Các baseline gồm BM25 trên title/body, random ranking và E5 gốc; có thể truyền nhiều attempt. Relevant cho Precision/Recall mặc định là teacher score `>= 0.8` (đổi bằng `--relevance-threshold`). NDCG dùng teacher score liên tục làm gain. Evaluation mặc định chạy 1.000 query-bootstrap samples, in percentile CI 95% cho từng metric và paired CI của chênh lệch từng hệ thống so với E5 gốc. Dùng `--bootstrap-samples 0` để tắt; đổi mức CI bằng `--confidence-level`, seed dùng `--seed`. Có thể lưu bảng metric bằng `--output output/retrieval_metrics.csv` và kết quả bootstrap dạng dài bằng `--bootstrap-output output/retrieval_bootstrap.csv`.

   Candidate pool chỉ gồm các pair đã được sinh và gán nhãn trong file test; mỗi pair được coi là hai chiều. Vì vậy Recall@K là recall trên **candidate pool đã gán nhãn**, không phải trên toàn bộ corpus; Recall được lấy trung bình trên query có ít nhất một candidate đạt ngưỡng. Paired bootstrap dùng cùng các query được lấy mẫu cho mọi hệ thống; CI của chênh lệch không chứa 0 cho thấy khác biệt theo bootstrap ở mức CI đã chọn, không phải bằng chứng về chất lượng theo human judgment. Do các query có thể dùng chung bài viết trong candidate graph, CI theo query là xấp xỉ và chưa mô hình hóa hoàn toàn phụ thuộc giữa các query. Random ranking là sanity baseline trên cùng candidate pool; không dùng teacher score làm baseline xếp hạng vì sẽ rò rỉ ground truth.

## Cấu trúc dữ liệu

- `data/cleaned_posts/documents.parquet`: dữ liệu raw đã làm sạch (nếu có thêm `data/cleaned_posts/comments.parquet` cùng thư mục, loader tự sắp xếp comment theo `score` giảm dần).
- `data/shuffle_order.json`: hoán vị cố định của `[0..N-1]`, 90% đầu là vùng `train`, 10% cuối là vùng `test`.
- `data/unlabeled/dataset_<id>/{train,test}.parquet` (và `.meta.json`): các bộ cặp chưa chấm được sinh bởi từng lần chạy `make_pairs.py`.
- `data/labeled/dataset_<id>/{train,test}.parquet` (và `.meta.json`): các bộ cặp đã chấm điểm bởi `score_pairs.py`, dùng chung `<id>` với thư mục tương ứng ở `data/unlabeled/`.
- `output/attempt_NN/{model, log.json}`: model đã lưu và log các bước train.

## Lưu dữ liệu lên Hugging Face

Đặt token trong `.env` với tên biến `hugging_face_hf_token`. Repo mặc định được cấu hình trong `src/config.py` là `NLightVN/SER` (`repo_type="model"`, tương ứng `https://huggingface.co/NLightVN/SER`); có thể ghi đè bằng `HF_REPO_ID` trong `.env` hoặc cờ `--hf-repo` / `--hf-repo-type`.

Các lệnh sinh dữ liệu đều hỗ trợ mode `--save-hf` để tự động upload file vừa lưu lên Hugging Face Hub theo **đường dẫn tương đương** với thư mục dự án (vd: `data/shuffle_order.json`, `data/unlabeled/dataset_01/train.parquet`, `data/labeled/dataset_01/train.parquet`):

```bash
python -m src.dataset.prepare --save-hf
python -m src.dataset.make_pairs --save-hf
python -m src.dataset.score_pairs --teacher qwen --save-hf
python -m src.modeling.train --fp16 --save-hf
```

Mặc định repo nếu tạo mới sẽ ở chế độ `private` (có thể đổi bằng `--hf-public`). Để upload thủ công các file hoặc thư mục dữ liệu có sẵn:

```bash
python -m src.common.hf_storage data/shuffle_order.json data/labeled
```
