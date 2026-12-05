"""Stable hashing for checkpoint invalidation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20  # 1 MiB


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def hash_text(text: str) -> str:
    return hash_bytes(text.encode("utf-8"))


def hash_obj(obj: Any) -> str:
    """Order-stable hash of any JSON-serialisable object."""
    try:
        payload = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        payload = repr(obj)
    return hash_text(payload)


def hash_file(path: Path | str, *, sample_large: bool = True) -> str:
    """Hash a file. Files over 64 MiB are sampled (head + tail + size) rather
    than read whole — a full hash of a 5 GB WAV would dominate stage runtime,
    and for invalidation purposes sampling is sufficient."""
    p = Path(path)
    if not p.exists():
        return f"missing:{p.name}"
    size = p.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode())
    with p.open("rb") as fh:
        if sample_large and size > (64 << 20):
            h.update(fh.read(_CHUNK))
            fh.seek(-_CHUNK, 2)
            h.update(fh.read(_CHUNK))
        else:
            while chunk := fh.read(_CHUNK):
                h.update(chunk)
    return h.hexdigest()[:16]
