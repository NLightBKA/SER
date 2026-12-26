import json
import re
from pathlib import Path

from src.config import OUTPUT_DIR


# Find all the attempt_NN folders in output folder
def list_attempts() -> list[Path]:
    if not OUTPUT_DIR.exists():
        return []
    return sorted(
        (d for d in OUTPUT_DIR.iterdir()
         if d.is_dir() and re.match(r"attempt_\d+$", d.name)),
        key=lambda d: int(re.search(r"\d+", d.name).group()),
    )


# Name the next attempt_NN folder and return dir
def get_next_attempt_dir() -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    existing = [
        int(re.search(r"\d+", d.name).group())
        for d in list_attempts()
    ]
    next_n = int(max(existing) + 1) if existing else 1
    path = OUTPUT_DIR / f"attempt_{next_n:02d}"
    path.mkdir(parents=True)
    return path


def get_attempt_dir(attempt_name: str | None = None) -> Path:
    if attempt_name is None:
        return get_next_attempt_dir()
    if not attempt_name or attempt_name in {".", ".."} or "/" in attempt_name or "\\" in attempt_name or Path(attempt_name).name != attempt_name:
        raise ValueError(f"Tên attempt không hợp lệ: {attempt_name!r}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    attempt_dir = OUTPUT_DIR / attempt_name
    attempt_dir.mkdir()
    return attempt_dir


def save_log(attempt_dir: Path, log_data: dict) -> Path:
    log_path = attempt_dir / "log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    return log_path
