"""Original files on a volume shared by the API and the workers.

The database stores only a key (a file name). To use object storage later, replace this module.
"""

from __future__ import annotations

import hashlib
from pathlib import Path, PureWindowsPath
from typing import BinaryIO, Optional
import uuid

from tarvis.core import config
from tarvis.ingestion.pdf import FileTooLargeError

_BLOCK = 1024 * 1024


def save_upload(source: BinaryIO, extension: str, max_bytes: int) -> tuple[str, str, int]:
    """Copy an upload to storage in blocks. Returns (key, sha256, size)."""
    config.ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    key = f"{uuid.uuid4().hex}.{extension.lower().lstrip('.')}"
    target = config.ORIGINALS_DIR / key
    digest, size = hashlib.sha256(), 0
    try:
        with target.open("wb") as out:
            while block := source.read(_BLOCK):
                size += len(block)
                if size > max_bytes:
                    raise FileTooLargeError(max(1, max_bytes // _BLOCK))
                digest.update(block)
                out.write(block)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return key, digest.hexdigest(), size


def path_for(key: Optional[str]) -> Optional[Path]:
    """Locate a stored file. The first release saved absolute paths; only their file name counts."""
    if not key:
        return None
    path = config.ORIGINALS_DIR / PureWindowsPath(key).name
    return path if path.is_file() else None


def delete(key: Optional[str]) -> None:
    path = path_for(key)
    if path is not None:
        path.unlink(missing_ok=True)
