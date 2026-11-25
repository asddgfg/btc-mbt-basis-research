"""Read receipts consistently and publish complete files, including on Windows."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def sha256_file(path: Path) -> str:
    """Hash large tapes and small policy receipts with bounded memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path):
    """Accept plain UTF-8 and the BOM used by the original PowerShell exports."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


@contextmanager
def atomic_text(path: Path, *, encoding: str = "utf-8"):
    """Keep the previous artifact intact if serialization fails mid-write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        mode="w",
        encoding=encoding,
        newline="",
        delete=False,
    )
    staged = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    """Publish a complete, human-readable JSON receipt."""
    with atomic_text(path) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
