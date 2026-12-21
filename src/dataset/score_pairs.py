import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common.posts import load_raw_posts, read_pairs_df, write_pairs_df
from src.common.text import post_prompt_text, teacher_text
from src.config import (
    QWEN_CHUNK_SIZE,
    QWEN_MAX_SEQ_LENGTH,
    QWEN_TEACHER_BATCH,
    QWEN_TEACHER_MODEL,
    RAW_PATH,
    SCORE_CHUNK_SIZE,
    TEACHER_BATCH,
    TEACHER_MODEL,
    TEST_PAIRS_PATH,
    TRAIN_PAIRS_PATH,
)

_TEACHER_PRESETS = {
    "bge": TEACHER_MODEL,
    "qwen": QWEN_TEACHER_MODEL,
}

_QWEN_PROMPT = (
    "Evaluate the relevance between these two Stack Overflow posts based on their Title, Content, and Comment.\n"
    "Score scale from 0 to 5:\n"
    "- 0: Completely unrelated topics\n"
    "- 1: Loosely related technology only\n"
    "- 2: Same domain, different problems\n"
    "- 3: Moderately related problems or concepts\n"
    "- 4: Closely related problems or helpful follow-up\n"
    "- 5: Same underlying problem or duplicate question\n"
    "Reply with ONLY a single digit from 0 to 5.\n\n"
    "Post A:\n{text_a}\n\n"
    "Post B:\n{text_b}\n\n"
    "Relevance score (0-5):"
)


def _is_qwen_llm(model_name: str) -> bool:
    return "qwen" in model_name.lower()


def _resolve_teacher(
    teacher_arg: str,
    comments_override: bool | None,
    batch_size: int | None,
    max_seq_length: int | None,
    chunk_size: int | None,
) -> tuple[str, bool, bool, int, int, int]:
    model_name = _TEACHER_PRESETS.get(teacher_arg.lower(), teacher_arg)
    is_llm = _is_qwen_llm(model_name)
    include_comments = is_llm if comments_override is None else comments_override
    bs = batch_size or (QWEN_TEACHER_BATCH if is_llm else TEACHER_BATCH)
    seq_len = max_seq_length or (QWEN_MAX_SEQ_LENGTH if is_llm else 512)
    chunk = chunk_size or (QWEN_CHUNK_SIZE if is_llm else SCORE_CHUNK_SIZE)
    return model_name, is_llm, include_comments, bs, seq_len, chunk


def _print_histogram(scores: np.ndarray, bins: int = 10) -> None:
    counts, edges = np.histogram(scores, bins=bins)
    max_c = max(counts) if len(counts) else 1
    print("\nPhân phối điểm teacher:")
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * max(1, int(round(30 * c / max_c))) if c > 0 else ""
        print(f"  [{lo:7.3f}, {hi:7.3f}): {c:>6}  {bar}")


def _update_meta(
    df: pd.DataFrame,
    labeled_path: Path,
    model_name: str,
    include_comments: bool,
) -> dict:
    all_scores = df["score"].dropna().to_numpy(dtype=float)
    meta_path = labeled_path.with_suffix(".meta.json")
    meta = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    meta.pop("ce_model", None)
    meta.update({
        "scored": bool(df["score"].notna().all()),
        "n_scored": int(df["score"].notna().sum()),
        "teacher_model": model_name,
        "teacher_include_comments": include_comments,
        "score_min": float(np.min(all_scores)),
        "score_max": float(np.max(all_scores)),
        "score_mean": float(np.mean(all_scores)),
    })
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def _load_bge_encoder(model_name: str, max_seq_length: int) -> SentenceTransformer:
    model = SentenceTransformer(model_name)
    model.max_seq_length = max_seq_length
    if torch.cuda.is_available():
        model.half()
    return model


def _score_chunk_bge(
    model: SentenceTransformer,
    sub: pd.DataFrame,
    posts: list[dict],
    include_comments: bool,
    batch_size: int,
    emb_cache: dict[int, np.ndarray],
) -> np.ndarray:
    needed = sorted((set(sub["id1"].astype(int)).union(sub["id2"].astype(int))) - emb_cache.keys())
    if needed:
        texts = [teacher_text(posts[pid], include_comments=include_comments) for pid in needed]
        new_embs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        for pid, vec in zip(needed, new_embs):
            emb_cache[pid] = vec
    e1 = np.vstack([emb_cache[int(a)] for a in sub["id1"]]).astype(np.float32)
    e2 = np.vstack([emb_cache[int(b)] for b in sub["id2"]]).astype(np.float32)
    return np.sum(e1 * e2, axis=1).astype(float)


def _load_qwen_llm(model_name: str) -> tuple[AutoModelForCausalLM, AutoTokenizer, list[int]]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()

    digit_ids = []
    for d in ("0", "1", "2", "3", "4", "5"):
        ids = tokenizer.encode(d, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Token chữ số '{d}' không phải 1 token đơn: {ids}")
        digit_ids.append(ids[0])
    return model, tokenizer, digit_ids


def _format_qwen_prompt(tokenizer: AutoTokenizer, text_a: str, text_b: str) -> str:
    content = _QWEN_PROMPT.format(text_a=text_a, text_b=text_b)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return content + " "


def _score_chunk_qwen(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    digit_ids: list[int],
    sub: pd.DataFrame,
    posts: list[dict],
    include_comments: bool,
    batch_size: int,
    max_seq_length: int,
) -> np.ndarray:
    t_texts: dict[int, str] = {}
    prompts: list[str] = []
    for a, b in zip(sub["id1"].astype(int), sub["id2"].astype(int)):
        for pid in (a, b):
            if pid not in t_texts:
                t_texts[pid] = post_prompt_text(posts[pid], include_comments=include_comments)
        prompts.append(_format_qwen_prompt(tokenizer, t_texts[a], t_texts[b]))

    scores = np.empty(len(prompts), dtype=float)
    weights = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], device=model.device)
    with torch.inference_mode():
        for i in tqdm(range(0, len(prompts), batch_size), desc="Qwen scoring"):
            batch_prompts = prompts[i : i + batch_size]
            inputs = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_length,
            ).to(model.device)
            logits = model(**inputs).logits[:, -1, digit_ids].float()
            probs = torch.softmax(logits, dim=-1)
            scores[i : i + len(batch_prompts)] = ((probs * weights).sum(dim=-1) / 5.0).cpu().numpy()
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm theo lô các cặp bằng teacher (BGE hoặc Qwen3-4B-Instruct).")
    parser.add_argument(
        "labeled_paths",
        type=Path,
        nargs="*",
        help="File .parquet cần chấm (mặc định: data/labeled/train.parquet và data/labeled/test.parquet).",
    )
    parser.add_argument(
        "--teacher",
        default="bge",
        help="Chọn teacher: 'bge' (mặc định, không comment), 'qwen' (Qwen3-4B-Instruct-2507, có comment) hoặc HF model id.",
    )
    parser.add_argument("--include-comments", dest="comments", action="store_true", default=None)
    parser.add_argument("--no-comments", dest="comments", action="store_false")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None, help="Số cặp mỗi lô lưu checkpoint.")
    parser.add_argument("--force", action="store_true", help="Chấm lại toàn bộ dù đã có cột score.")
    args = parser.parse_args()

    paths = args.labeled_paths or [p for p in (TRAIN_PAIRS_PATH, TEST_PAIRS_PATH) if p.exists()]
    if not paths:
        raise FileNotFoundError(
            f"Không tìm thấy file nào để chấm ở {TRAIN_PAIRS_PATH} hoặc {TEST_PAIRS_PATH}. "
            "Hãy chạy `python -m src.dataset.make_pairs` trước."
        )

    model_name, is_llm, include_comments, batch_size, seq_len, chunk_size = _resolve_teacher(
        args.teacher, args.comments, args.batch_size, args.max_seq_length, args.chunk_size
    )

    pending: list[tuple[Path, pd.DataFrame, np.ndarray]] = []
    for p in paths:
        df = read_pairs_df(p)
        todo_idx = np.arange(len(df)) if args.force else np.flatnonzero(df["score"].isna().to_numpy())
        if len(todo_idx) == 0:
            print(f"Tất cả {len(df)} cặp trong {p} đã có điểm score. Dùng --force nếu muốn chấm lại.")
            continue
        if not is_llm:
            todo_idx = todo_idx[np.lexsort((df["id2"].to_numpy()[todo_idx], df["id1"].to_numpy()[todo_idx]))]
        pending.append((p, df, todo_idx))

    if not pending:
        return

    posts = load_raw_posts(RAW_PATH)
    mode_str = "LLM-judge (0-5 expected)" if is_llm else "Bi-encoder cosine"
    print(
        f"Loading teacher [{mode_str}]: {model_name} "
        f"(comments={include_comments}, batch={batch_size}, max_seq={seq_len}, chunk={chunk_size})..."
    )
    if is_llm:
        qwen_model, qwen_tok, digit_ids = _load_qwen_llm(model_name)
    else:
        bge_model = _load_bge_encoder(model_name, seq_len)
        emb_cache: dict[int, np.ndarray] = {}

    for labeled_path, df, todo_idx in pending:
        print(f"\nScoring {labeled_path} ({len(todo_idx)}/{len(df)} cặp cần chấm)...")
        score_col = df.columns.get_loc("score")

        for i in range(0, len(todo_idx), chunk_size):
            chunk_rows = todo_idx[i : i + chunk_size]
            sub = df.iloc[chunk_rows]
            if is_llm:
                df.iloc[chunk_rows, score_col] = _score_chunk_qwen(
                    qwen_model, qwen_tok, digit_ids, sub, posts, include_comments, batch_size, seq_len
                )
            else:
                df.iloc[chunk_rows, score_col] = _score_chunk_bge(
                    bge_model, sub, posts, include_comments, batch_size, emb_cache
                )

            write_pairs_df(df, labeled_path)
            meta = _update_meta(df, labeled_path, model_name, include_comments)
            print(f"  Checkpoint lô {i // chunk_size + 1}: {meta['n_scored']}/{len(df)} cặp đã chấm")

        print(f"Đã cập nhật điểm vào {labeled_path}")
        _print_histogram(df["score"].dropna().to_numpy(dtype=float))


if __name__ == "__main__":
    main()
