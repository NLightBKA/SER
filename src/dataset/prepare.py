import argparse
import json
import random

from src.common.hf_storage import add_hf_args, sync_paths_to_hf
from src.common.posts import file_sha256, get_regions, load_raw_posts
from src.config import ORDER_PATH, RAW_PATH, ROOT, SEED


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo thứ tự shuffle cố định cho dataset.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true", help="Ghi đè shuffle_order.json nếu đã tồn tại.")
    add_hf_args(parser)
    args = parser.parse_args()

    if ORDER_PATH.exists() and not args.force:
        print(f"{ORDER_PATH} đã tồn tại. Dùng --force nếu muốn tạo lại.")
        return

    posts = load_raw_posts(RAW_PATH)
    n = len(posts)
    order = list(range(n))
    random.Random(args.seed).shuffle(order)

    try:
        raw_rel = RAW_PATH.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        raw_rel = str(RAW_PATH)

    payload = {
        "seed": args.seed,
        "n": n,
        "raw_path": raw_rel,
        "raw_sha256": file_sha256(RAW_PATH),
        "order": order,
    }
    ORDER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ORDER_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    train_r, test_r = get_regions(n)
    print(f"Đã ghi {ORDER_PATH} (n={n}, n_train={len(train_r)}, n_test={len(test_r)})")
    print(f"TRAIN: pos [0, {train_r.stop}), TEST: pos [{test_r.start}, {test_r.stop})")
    sync_paths_to_hf([ORDER_PATH], args)


if __name__ == "__main__":
    main()
