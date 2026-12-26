from pathlib import Path

ROOT             = Path(__file__).resolve().parent.parent       # Thư mục gốc dự án (SER/)
DATA_DIR          = ROOT / "data"                                 # Thư mục chứa dữ liệu
CLEANED_POSTS_DIR = DATA_DIR / "cleaned_posts"                    # Thư mục dữ liệu bài viết đã làm sạch
RAW_PATH          = CLEANED_POSTS_DIR / "documents.parquet"       # File dữ liệu gốc (310K bài thật)
ORDER_PATH        = DATA_DIR / "shuffle_order.json"               # Thứ tự shuffle cố định (commit lên git)
UNLABELED_DIR     = DATA_DIR / "unlabeled"                        # Chứa dataset_<id>/{train,test}.parquet chưa chấm
LABELED_DIR       = DATA_DIR / "labeled"                          # Chứa dataset_<id>/{train,test}.parquet đã chấm
OUTPUT_DIR        = ROOT / "output"                               # Thư mục lưu các attempt_NN
SYSTEM_PROMPT_PATH = ROOT / "src" / "api" / "system_prompt.txt"   # Prompt chấm điểm LLM qua API (lựa chọn thay teacher)

HF_TOKEN_ENV = "hugging_face_hf_token"                          # Biến token HF trong .env / environment
HF_REPO_ID   = "NLightVN/SER"                                   # Repo mặc định (https://huggingface.co/NLightVN/SER)
HF_REPO_TYPE = "model"                                          # Loại repo mặc định trên Hugging Face Hub

SEED         = 42                                    # Seed cố định để tái lập kết quả
HOLDOUT_FRAC = 0.1                                   # Tỷ lệ vùng TEST ở cuối thứ tự đã shuffle

BASE_MODEL         = "intfloat/multilingual-e5-small"  # Bi-encoder student & dense retriever ban đầu
TEACHER_MODEL      = "BAAI/bge-base-en-v1.5"           # Teacher bi-encoder mặc định (không comment)
QWEN_TEACHER_MODEL = "Qwen/Qwen3-4B-Instruct-2507"     # Teacher LLM (~4B, chấm cặp có comment)
E5_PREFIX          = "query: "                         # Prefix thống nhất cho mọi input đưa vào e5

MAX_WORDS      = 256                              # Giữ lại để tương thích nếu gọi truncate_words
MAX_CHARS      = 1500                             # Giới hạn ký tự tổng; post dài hơn vẫn giữ nguyên, chỉ cắt bớt atom comment
MAX_SEQ_LENGTH = 256                              # Độ dài token tối đa của student model

# API host local để LLM lấy dữ liệu chấm điểm (xem src/api/server.py) — lựa chọn
# thay thế bước chấm bằng teacher ở score_pairs.py, không bắt buộc dùng.
# Batch size chỉ cấu hình tại đây (không có cờ CLI): đổi giá trị sẽ đánh số lại batch.
API_HOST       = "127.0.0.1"
API_PORT       = 8000
API_BATCH_SIZE = 50     # Số cặp cố định trong mỗi batch gửi cho LLM
API_MAX_CHARS  = 16000  # Trần ký tự title+body+comments của mỗi bài trong batch

# Số cặp sinh ra cho mỗi query theo từng nguồn (xem src/dataset/make_pairs.py)
N_DENSE, N_DENSE_MID, N_TAG, N_RANDOM, N_FAR = 10, 5, 5, 5, 10
DENSE_MID_RANGE = (10, 50)                        # Khoảng rank [10, 50) của dense retrieval cho cặp trung bình
TAG_MAX_DF_FRAC = 0.01                            # Ngưỡng tag hiếm: df <= max(10, 1% kích thước pool)

EMBED_BATCH         = 128                         # Batch size khi encode bằng e5
TEACHER_BATCH       = 128                         # Batch size khi chấm bằng BGE teacher
QWEN_TEACHER_BATCH  = 8                           # Batch size khi chấm cặp bằng Qwen3-4B-Instruct
QWEN_MAX_SEQ_LENGTH = 2048                        # Độ dài token tối đa cho cặp (giữ trọn post dài + comments) trên Qwen
MAKE_CHUNK_SIZE     = 50_000                      # Số query mỗi lô khi lưu checkpoint ở make_pairs
SCORE_CHUNK_SIZE    = 100_000                     # Số cặp mỗi lô khi lưu checkpoint ở score_pairs
QWEN_CHUNK_SIZE     = 2_000                       # Số cặp mỗi lô checkpoint khi chấm bằng LLM
