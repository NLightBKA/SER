import argparse
import os
from pathlib import Path
from typing import Iterable

from src.config import HF_REPO_ID, HF_REPO_TYPE, HF_TOKEN_ENV, ROOT

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback for minimal environments
    load_dotenv = None


def load_env_file(env_path: Path = ROOT / ".env") -> None:
    """Load key=value pairs from .env without overriding already-set env vars."""
    if not env_path.exists():
        return
    if load_dotenv is not None:
        load_dotenv(env_path, override=False)
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def get_hf_token(token: str | None = None, env_path: Path = ROOT / ".env") -> str:
    """Resolve HF token from argument, `hugging_face_hf_token`, or `HF_TOKEN`."""
    if token:
        return token
    load_env_file(env_path)
    resolved = os.environ.get(HF_TOKEN_ENV) or os.environ.get("HF_TOKEN")
    if not resolved:
        raise ValueError(
            f"Không tìm thấy token Hugging Face. Hãy đặt `{HF_TOKEN_ENV}` "
            f"(hoặc `HF_TOKEN`) trong {env_path} hoặc biến môi trường."
        )
    return resolved


def resolve_hf_repo_id(repo_id: str | None = None, env_path: Path = ROOT / ".env") -> str:
    """Resolve target HF repo_id from argument, `HF_REPO_ID` in env/.env, or `src.config.HF_REPO_ID`."""
    if repo_id:
        return repo_id
    load_env_file(env_path)
    resolved = os.environ.get("HF_REPO_ID") or HF_REPO_ID
    if not resolved:
        raise ValueError(
            "Thiếu Hugging Face repo id. Truyền `--hf-repo <username>/<repo_name>` "
            f"hoặc đặt `HF_REPO_ID` trong {env_path}."
        )
    return resolved


def repo_path_for(local_path: Path | str, root: Path = ROOT) -> str:
    """Map a local project path to its equivalent POSIX path inside the HF repo.

    Uses lexical normalization (`os.path.abspath`) first so symlinks inside the
    project (e.g. Colab Drive symlinks for `data/unlabeled`, `data/labeled`,
    `output`) preserve their logical path inside the repo.
    """
    raw_p = Path(os.path.abspath(os.fspath(local_path)))
    raw_r = Path(os.path.abspath(os.fspath(root)))
    try:
        return raw_p.relative_to(raw_r).as_posix()
    except ValueError:
        pass

    p = Path(local_path).resolve()
    r = Path(root).resolve()
    try:
        return p.relative_to(r).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"Đường dẫn {p} nằm ngoài thư mục gốc dự án {r}, không thể ánh xạ sang HF repo."
        ) from exc


def add_hf_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared Hugging Face save-mode flags to a CLI parser."""
    parser.add_argument(
        "--save-hf",
        action="store_true",
        help="Tải dữ liệu vừa lưu lên Hugging Face Hub theo đường dẫn tương đương trong dự án.",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help=f"Repo id trên Hugging Face (mặc định: {HF_REPO_ID}, hoặc đọc từ HF_REPO_ID trong .env).",
    )
    parser.add_argument(
        "--hf-repo-type",
        choices=["dataset", "model", "space"],
        default=HF_REPO_TYPE,
        help=f"Loại repo Hugging Face (mặc định: {HF_REPO_TYPE}).",
    )
    parser.add_argument(
        "--hf-public",
        action="store_true",
        help="Tạo repo công khai nếu repo chưa tồn tại (mặc định: private).",
    )


def _get_api(token: str | None = None):
    from huggingface_hub import HfApi

    return HfApi(token=get_hf_token(token))


def ensure_hf_repo(
    api,
    repo_id: str,
    repo_type: str = HF_REPO_TYPE,
    private: bool = True,
) -> None:
    api.create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        private=private,
        exist_ok=True,
    )


def upload_file_to_hf(
    local_path: Path | str,
    repo_id: str | None = None,
    *,
    token: str | None = None,
    repo_type: str = HF_REPO_TYPE,
    private: bool = True,
    commit_message: str | None = None,
    root: Path = ROOT,
    create_repo: bool = True,
) -> str:
    """Upload a single local file to the equivalent path in a Hugging Face repo."""
    p = Path(local_path)
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy file để tải lên HF: {p}")

    target_repo = resolve_hf_repo_id(repo_id)
    path_in_repo = repo_path_for(p, root=root)
    api = _get_api(token)
    if create_repo:
        ensure_hf_repo(api, target_repo, repo_type=repo_type, private=private)

    api.upload_file(
        path_or_fileobj=str(p),
        path_in_repo=path_in_repo,
        repo_id=target_repo,
        repo_type=repo_type,
        commit_message=commit_message or f"Upload {path_in_repo}",
    )
    return path_in_repo


def upload_files_to_hf(
    local_paths: Iterable[Path | str],
    repo_id: str | None = None,
    *,
    token: str | None = None,
    repo_type: str = HF_REPO_TYPE,
    private: bool = True,
    commit_message: str | None = None,
    root: Path = ROOT,
) -> list[str]:
    """Upload multiple local files to their equivalent paths in a Hugging Face repo."""
    paths = [Path(p) for p in local_paths]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Không tìm thấy file để tải lên HF: {', '.join(missing)}")

    target_repo = resolve_hf_repo_id(repo_id)
    api = _get_api(token)
    ensure_hf_repo(api, target_repo, repo_type=repo_type, private=private)

    uploaded: list[str] = []
    for p in paths:
        path_in_repo = repo_path_for(p, root=root)
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=path_in_repo,
            repo_id=target_repo,
            repo_type=repo_type,
            commit_message=commit_message or f"Upload {path_in_repo}",
        )
        uploaded.append(path_in_repo)
    return uploaded


def upload_folder_to_hf(
    local_dir: Path | str,
    repo_id: str | None = None,
    *,
    token: str | None = None,
    repo_type: str = HF_REPO_TYPE,
    private: bool = True,
    commit_message: str | None = None,
    root: Path = ROOT,
) -> str:
    """Upload a local directory to the equivalent path in a Hugging Face repo."""
    d = Path(local_dir)
    if not d.is_dir():
        raise NotADirectoryError(f"Không tìm thấy thư mục để tải lên HF: {d}")

    target_repo = resolve_hf_repo_id(repo_id)
    path_in_repo = repo_path_for(d, root=root)
    api = _get_api(token)
    ensure_hf_repo(api, target_repo, repo_type=repo_type, private=private)

    api.upload_folder(
        folder_path=str(d),
        path_in_repo=path_in_repo,
        repo_id=target_repo,
        repo_type=repo_type,
        commit_message=commit_message or f"Upload folder {path_in_repo}",
    )
    return path_in_repo


def sync_paths_to_hf(
    paths: Iterable[Path | str],
    args: argparse.Namespace,
    commit_message: str | None = None,
) -> None:
    """Upload files or directories if `--save-hf` is enabled on CLI args."""
    if not getattr(args, "save_hf", False):
        return

    repo_id = resolve_hf_repo_id(getattr(args, "hf_repo", None))
    repo_type = getattr(args, "hf_repo_type", HF_REPO_TYPE)
    private = not getattr(args, "hf_public", False)

    target_paths = [Path(p) for p in paths]
    files = [p for p in target_paths if p.is_file()]
    dirs = [p for p in target_paths if p.is_dir()]
    missing = [str(p) for p in target_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Không tìm thấy đường dẫn để tải lên HF: {', '.join(missing)}")

    uploaded: list[str] = []
    if files:
        uploaded.extend(
            upload_files_to_hf(
                files,
                repo_id=repo_id,
                repo_type=repo_type,
                private=private,
                commit_message=commit_message,
            )
        )
    for d in dirs:
        uploaded.append(
            upload_folder_to_hf(
                d,
                repo_id=repo_id,
                repo_type=repo_type,
                private=private,
                commit_message=commit_message,
            )
        )
    if uploaded:
        print(f"  [HF] Đã tải lên {repo_id} ({repo_type}): {', '.join(uploaded)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tải các file/thư mục dữ liệu local lên Hugging Face Hub theo đường dẫn tương đương."
    )
    parser.add_argument("paths", type=Path, nargs="+", help="Các file hoặc thư mục nằm trong dự án cần tải lên.")
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help=f"Repo id trên Hugging Face (mặc định: {HF_REPO_ID}, hoặc đọc từ HF_REPO_ID trong .env).",
    )
    parser.add_argument(
        "--hf-repo-type",
        choices=["dataset", "model", "space"],
        default=HF_REPO_TYPE,
    )
    parser.add_argument("--hf-public", action="store_true")
    parser.add_argument("--message", type=str, default=None, help="Commit message tùy chỉnh trên Hugging Face.")
    args = parser.parse_args()
    args.save_hf = True
    sync_paths_to_hf(args.paths, args, commit_message=args.message)


if __name__ == "__main__":
    main()
