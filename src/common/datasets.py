import re
from pathlib import Path

from src.config import LABELED_DIR, UNLABELED_DIR

_DATASET_NUM_RE = re.compile(r"^dataset_(\d+)$")


def normalize_dataset_id(raw: str) -> str:
    """Normalize '01', '1', or 'dataset_01' into 'dataset_<id>'."""
    s = raw.strip()
    if not s:
        raise ValueError("dataset id không được rỗng.")
    if s.isdigit():
        return f"dataset_{int(s):02d}"
    if s.startswith("dataset_"):
        return s
    return f"dataset_{s}"


def _dataset_sort_key(path: Path) -> tuple[int, int, str]:
    m = _DATASET_NUM_RE.match(path.name)
    if m:
        return (0, int(m.group(1)), path.name)
    return (1, 0, path.name)


def list_dataset_dirs(base_dir: Path) -> list[Path]:
    """List all dataset_<id> folders inside base_dir, sorted numerically when possible."""
    if not base_dir.exists():
        return []
    return sorted(
        (d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith("dataset_")),
        key=_dataset_sort_key,
    )


def get_next_dataset_id(
    unlabeled_dir: Path = UNLABELED_DIR,
    labeled_dir: Path = LABELED_DIR,
) -> str:
    """Compute the next sequential dataset_NN id across unlabeled and labeled dirs."""
    max_num = 0
    for base in (unlabeled_dir, labeled_dir):
        for d in list_dataset_dirs(base):
            m = _DATASET_NUM_RE.match(d.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
    return f"dataset_{max_num + 1:02d}"


def create_next_unlabeled_dataset_dir(
    unlabeled_dir: Path = UNLABELED_DIR,
    labeled_dir: Path = LABELED_DIR,
) -> tuple[str, Path]:
    """Create and return (dataset_id, path) for a new data/unlabeled/dataset_NN folder."""
    dataset_id = get_next_dataset_id(unlabeled_dir=unlabeled_dir, labeled_dir=labeled_dir)
    dataset_dir = unlabeled_dir / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=False)
    return dataset_id, dataset_dir


def resolve_latest_dataset_id(base_dir: Path) -> str:
    """Return the latest dataset_<id> name in base_dir, raising if none exists."""
    dirs = list_dataset_dirs(base_dir)
    if not dirs:
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset_<id> nào trong {base_dir}.")
    return dirs[-1].name


def dataset_region_path(base_dir: Path, dataset_id: str, region: str) -> Path:
    return base_dir / normalize_dataset_id(dataset_id) / f"{region}.parquet"
