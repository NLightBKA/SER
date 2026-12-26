"""
Fine-tune bi-encoder (multilingual-e5-small) từ các file pairs đã được chấm điểm
(bằng teacher ở score_pairs.py, hoặc bằng LLM lấy dữ liệu qua API ở src/api/server.py).
Output lưu tại: output/attempt_NN/model và output/attempt_NN/log.json
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.losses import CosineSimilarityLoss
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from transformers import TrainerCallback, TrainerControl, TrainerState

from src.common.datasets import (
    dataset_region_path,
    normalize_dataset_id,
    resolve_latest_dataset_id,
)
from src.common.hf_storage import add_hf_args, sync_paths_to_hf
from src.common.posts import load_raw_posts, read_pairs_df
from src.common.text import student_text, with_prefix
from src.config import BASE_MODEL, LABELED_DIR, MAX_SEQ_LENGTH, OUTPUT_DIR, RAW_PATH, SEED
from src.modeling.artifacts import get_attempt_dir, list_attempts, save_log

WARMUP_RATIO = 0.1


def make_label_fn(train_scores: np.ndarray, mode: str) -> Callable[[np.ndarray], np.ndarray]:
    train_arr = np.asarray(train_scores, dtype=float)
    if mode == "rank":
        sorted_train = np.sort(train_arr)
        n = len(sorted_train)
        return lambda x: np.searchsorted(sorted_train, np.asarray(x, dtype=float)) / n
    if mode == "sigmoid":
        return lambda x: 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=float), -50.0, 50.0)))
    if mode == "minmax":
        lo, hi = float(np.min(train_arr)), float(np.max(train_arr))
        if hi > lo:
            return lambda x: np.clip((np.asarray(x, dtype=float) - lo) / (hi - lo), 0.0, 1.0)
        return lambda x: np.zeros(len(x), dtype=float)
    raise ValueError(f"label-mode không hợp lệ: {mode}")


def load_checked_pairs(paths: list[Path], expected_region: str, required: bool = True) -> pd.DataFrame:
    frames = []
    for p in paths:
        meta_path = p.with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if "region" in meta and meta["region"] != expected_region:
                raise ValueError(f"{p} thuộc vùng '{meta['region']}', yêu cầu '{expected_region}'.")
        df = read_pairs_df(p)
        if "region" in df.columns:
            df = df[df["region"] == expected_region]
        if len(df) == 0:
            continue
        if df["score"].isna().any():
            raise ValueError(
                f"{p} có cặp vùng '{expected_region}' chưa chấm điểm (NaN). "
                "Hãy chấm điểm trước bằng teacher (`python -m src.dataset.score_pairs`) "
                "hoặc bằng LLM qua API (`python -m src.api.server`) rồi đặt kết quả vào data/labeled/."
            )
        frames.append(df[["id1", "id2", "score"]])
    if not frames:
        if required:
            raise ValueError(f"Không tìm thấy cặp nào thuộc vùng '{expected_region}' trong {[str(p) for p in paths]}.")
        return pd.DataFrame(columns=["id1", "id2", "score"])
    return pd.concat(frames, ignore_index=True)


def dedupe_pairs(df: pd.DataFrame) -> pd.DataFrame:
    seen: set[tuple[int, int]] = set()
    keep_idx: list[int] = []
    for i, (a, b) in enumerate(zip(df["id1"].astype(int), df["id2"].astype(int))):
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            keep_idx.append(i)
    return df.iloc[keep_idx].reset_index(drop=True)


def balance_by_score(df: pd.DataFrame, n_bins: int = 5, seed: int = SEED) -> pd.DataFrame:
    if len(df) == 0:
        return df
    scores = df["score"].to_numpy(dtype=float)
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi <= lo:
        return df
    edges = np.linspace(lo, hi, n_bins + 1)
    bin_ids = np.clip(np.digitize(scores, edges[1:-1], right=False), 0, n_bins - 1)
    counts = [int(np.sum(bin_ids == b)) for b in range(n_bins)]
    cap = int(np.median([c for c in counts if c > 0]))

    rng = np.random.default_rng(seed)
    parts = []
    for b in range(n_bins):
        idx = np.flatnonzero(bin_ids == b)
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        if len(idx):
            parts.append(df.iloc[idx])
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_hf_dataset(df: pd.DataFrame, texts: dict[int, str], labels: np.ndarray) -> Dataset:
    return Dataset.from_dict({
        "sentence1": [texts[int(a)] for a in df["id1"]],
        "sentence2": [texts[int(b)] for b in df["id2"]],
        "label": [float(v) for v in labels],
    })


def _resolve_resume(resume_arg: str) -> tuple[Path, Path, list[dict]]:
    p = Path(resume_arg)
    if p.is_dir() and p.name.startswith("checkpoint-"):
        ckpt_dir = p
        attempt_dir = p.parent.parent
    else:
        attempt_dir = p if p.is_dir() else (OUTPUT_DIR / resume_arg)
        ckpt_root = attempt_dir / "checkpoints"
        ckpts = sorted(
            (d for d in ckpt_root.glob("checkpoint-*") if d.is_dir()),
            key=lambda d: int(d.name.split("-")[-1]),
        )
        if not ckpts:
            raise FileNotFoundError(f"Không tìm thấy checkpoint-* trong {ckpt_root}.")
        ckpt_dir = ckpts[-1]
    prior_entries: list[dict] = []
    log_path = attempt_dir / "log.json"
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            prior_entries = json.load(f).get("training_steps", [])
    return attempt_dir, ckpt_dir, prior_entries


class StepLogger(TrainerCallback):
    def __init__(self, attempt_dir: Path, meta_info: dict, initial_entries: list[dict] | None = None):
        self.attempt_dir = attempt_dir
        self.meta_info = meta_info
        self.entries: list[dict] = list(initial_entries or [])
        self.flush()

    def on_log(self, args, state: TrainerState, control: TrainerControl, logs: dict = None, **kwargs):
        if not logs:
            return
        entry = {
            "step": state.global_step,
            "epoch": round(state.epoch, 3) if state.epoch is not None else None,
        }
        for key, digits in (("loss", 6), ("eval_loss", 6)):
            if key in logs:
                entry[key] = round(logs[key], digits)
        if "learning_rate" in logs:
            entry["learning_rate"] = logs["learning_rate"]
        self.entries.append(entry)

        parts = [f"  step {entry['step']:>4}"]
        if entry.get("epoch") is not None:
            parts.append(f"epoch {entry['epoch']}")
        for key in ("loss", "eval_loss"):
            if key in entry:
                parts.append(f"{key} {entry[key]:.6f}")
        print(" | ".join(parts))
        self.flush()

    def flush(self):
        save_log(self.attempt_dir, {**self.meta_info, "training_steps": self.entries})


def train() -> None:
    parser = argparse.ArgumentParser(description="Train bi-encoder từ các file pairs đã chấm điểm.")
    parser.add_argument("--dataset", type=str, default=None, help="ID dataset trong data/labeled/ (mặc định: mới nhất).")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL, help="Tên Hugging Face model hoặc đường dẫn model local dùng làm base model.")
    parser.add_argument("--data", type=Path, nargs="*", default=[])
    parser.add_argument("--eval-data", type=Path, nargs="*", default=[])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--label-mode", choices=["rank", "sigmoid", "minmax"], default="rank")
    parser.add_argument("--no-comments", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--balance", action="store_true", help="Cân bằng tập train theo 5 bin điểm (undersample bin vượt median).")
    parser.add_argument("--save-steps", type=int, default=1000, help="Lưu checkpoint định kỳ mỗi N step (0 = theo epoch).")
    parser.add_argument("--attempt-name", type=str, default=None, help="Tên thư mục lưu output/<tên> thay vì tự tạo attempt_NN.")
    parser.add_argument("--resume", type=str, default=None, help="Tên attempt (vd attempt_01) hoặc đường dẫn checkpoint để train tiếp.")
    add_hf_args(parser)
    args = parser.parse_args()
    if args.resume and args.attempt_name:
        parser.error("--attempt-name không dùng cùng --resume.")

    if args.data:
        train_paths = args.data
        dataset_id = normalize_dataset_id(args.dataset) if args.dataset else None
    else:
        dataset_id = (
            normalize_dataset_id(args.dataset)
            if args.dataset
            else resolve_latest_dataset_id(LABELED_DIR)
        )
        train_paths = [dataset_region_path(LABELED_DIR, dataset_id, "train")]

    raw_train_df = load_checked_pairs(train_paths, expected_region="train")
    train_df = dedupe_pairs(raw_train_df)
    print(f"Train pairs: {len(raw_train_df)} -> sau dedupe: {len(train_df)}")
    if args.balance:
        train_df = balance_by_score(train_df, seed=SEED)
        print(f"Sau --balance: {len(train_df)} cặp")

    if args.eval_data:
        eval_paths = args.eval_data
    elif dataset_id and dataset_region_path(LABELED_DIR, dataset_id, "test").exists():
        eval_paths = [dataset_region_path(LABELED_DIR, dataset_id, "test")]
    else:
        eval_paths = train_paths
    raw_eval_df = load_checked_pairs(eval_paths, expected_region="test", required=bool(args.eval_data))
    eval_df = dedupe_pairs(raw_eval_df) if len(raw_eval_df) else None
    if eval_df is not None:
        print(f"Eval pairs : {len(raw_eval_df)} -> sau dedupe: {len(eval_df)}")

    include_comments = not args.no_comments
    prev = list_attempts()
    print("Existing attempts:", ", ".join(p.name for p in prev) if prev else "none")
    if args.resume:
        attempt_dir, resume_ckpt, prior_entries = _resolve_resume(args.resume)
        print(f"Resuming {attempt_dir.name} từ {resume_ckpt}")
    else:
        attempt_dir = get_attempt_dir(args.attempt_name)
        resume_ckpt, prior_entries = None, []
    model_dir = attempt_dir / "model"
    print(f"\n{'='*52}\n  Starting: {attempt_dir.name} | {datetime.now():%Y-%m-%d %H:%M:%S}\n{'='*52}\n")

    label_fn = make_label_fn(train_df["score"].to_numpy(), args.label_mode)
    posts = load_raw_posts(RAW_PATH)
    needed_ids = set(train_df["id1"].astype(int)).union(train_df["id2"].astype(int))
    if eval_df is not None:
        needed_ids.update(eval_df["id1"].astype(int))
        needed_ids.update(eval_df["id2"].astype(int))

    texts = {pid: with_prefix(student_text(posts[pid], include_comments)) for pid in needed_ids}
    train_dataset = build_hf_dataset(train_df, texts, label_fn(train_df["score"].to_numpy()))
    eval_dataset = (
        build_hf_dataset(eval_df, texts, label_fn(eval_df["score"].to_numpy()))
        if eval_df is not None else None
    )

    print(f"Loading model: {args.base_model}")
    model = SentenceTransformer(args.base_model)
    model.max_seq_length = MAX_SEQ_LENGTH
    loss = CosineSimilarityLoss(model)

    ta_kwargs = dict(
        output_dir=str(attempt_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=WARMUP_RATIO,
        logging_steps=50,
        save_strategy="steps" if args.save_steps > 0 else "epoch",
        save_total_limit=2,
        fp16=args.fp16,
        report_to="none",
        seed=SEED,
    )
    if args.save_steps > 0:
        ta_kwargs["save_steps"] = args.save_steps
    if eval_dataset is not None:
        ta_kwargs["eval_strategy"] = "epoch"
    training_args = SentenceTransformerTrainingArguments(**ta_kwargs)

    meta_info = {
        "attempt": attempt_dir.name, "timestamp": datetime.now().isoformat(),
        "base_model": args.base_model, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "warmup_ratio": WARMUP_RATIO, "n_posts": len(posts),
        "data_files": [str(p) for p in train_paths], "eval_files": [str(p) for p in eval_paths],
        "n_pairs_raw": len(raw_train_df), "n_pairs": len(train_df), "balanced": args.balance,
        "label_mode": args.label_mode, "include_comments": include_comments,
        "max_seq_length": MAX_SEQ_LENGTH, "seed": SEED,
    }
    logger = StepLogger(attempt_dir, meta_info, initial_entries=prior_entries)
    trainer = SentenceTransformerTrainer(
        model=model, args=training_args, train_dataset=train_dataset,
        eval_dataset=eval_dataset, loss=loss, callbacks=[logger],
    )

    try:
        print("Training...\n")
        trainer.train(resume_from_checkpoint=str(resume_ckpt) if resume_ckpt else None)
    except KeyboardInterrupt:
        print("\nTraining Interrupted. Saving current state...")
    finally:
        model.save(str(model_dir))
        logger.flush()
        print(f"\nModel saved: {model_dir}\nLog saved  : {attempt_dir / 'log.json'}\n")
        sync_paths_to_hf(
            [model_dir, attempt_dir / "log.json"],
            args,
            commit_message=f"Upload {attempt_dir.name} model and log",
        )


if __name__ == "__main__":
    train()
