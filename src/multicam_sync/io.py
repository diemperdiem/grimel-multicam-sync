from pathlib import Path


class InputError(Exception):
    """Raised when a user-supplied input path is invalid."""


def validate_video_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.exists():
        raise InputError(f"File not found: {path}")
    if not path.is_file():
        raise InputError(f"Not a regular file: {path}")
    try:
        with path.open("rb"):
            pass
    except OSError as exc:
        raise InputError(f"Cannot read {path}: {exc}") from exc
    return path.resolve()
