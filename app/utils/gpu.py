"""GPU discipline.

On a 6 GB card, ASR (~2.9 GB) + alignment (~1.5 GB) + diarization (~2.5 GB)
cannot be resident together. `model_context` guarantees release between stages
rather than relying on the caller to remember.
"""
from __future__ import annotations

import gc
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from app.core.logging import get_logger


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def cuda_available() -> bool:
    t = _torch()
    return bool(t and t.cuda.is_available())


def free_vram_gb() -> float:
    t = _torch()
    if not (t and t.cuda.is_available()):
        return 0.0
    try:
        return t.cuda.mem_get_info()[0] / 1e9
    except Exception:
        return 0.0


def total_vram_gb() -> float:
    t = _torch()
    if not (t and t.cuda.is_available()):
        return 0.0
    try:
        return t.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:
        return 0.0


def resolve_device(requested: str, *, need_gb: float = 0.0, stage: str = "gpu") -> str:
    """Resolve 'auto' to cuda/cpu, and refuse cuda when VRAM is short.

    Falling back to CPU with a warning is always better than an OOM two stages
    later, which is far harder to diagnose.
    """
    log = get_logger()
    if requested == "cpu":
        return "cpu"
    if not cuda_available():
        if requested == "cuda":
            log.warn(stage, "CUDA requested but unavailable — using CPU")
        return "cpu"
    if need_gb:
        free = free_vram_gb()
        if free < need_gb * 1.15:      # 15% headroom for fragmentation
            log.warn(stage, f"needs ~{need_gb:.1f} GB, only {free:.2f} GB free "
                            f"— falling back to CPU")
            return "cpu"
    return "cuda"


def release() -> None:
    gc.collect()
    t = _torch()
    if t and t.cuda.is_available():
        t.cuda.empty_cache()
        try:
            t.cuda.synchronize()
        except Exception:
            pass


@contextmanager
def model_context(loader: Callable[[], Any], name: str,
                  stage: str = "gpu") -> Iterator[Any]:
    """Load a heavy model, guarantee its VRAM is released afterwards."""
    log = get_logger()
    model = None
    before = free_vram_gb()
    if before:
        log.debug(stage, f"loading {name} (free VRAM {before:.2f} GB)")
    try:
        model = loader()
        yield model
    finally:
        del model
        release()
        after = free_vram_gb()
        if after:
            log.debug(stage, f"released {name} (free VRAM {after:.2f} GB)")


def device_report() -> dict[str, Any]:
    t = _torch()
    if not t:
        return {"torch": False, "cuda": False}
    if not t.cuda.is_available():
        return {"torch": True, "cuda": False}
    try:
        props = t.cuda.get_device_properties(0)
        return {
            "torch": True, "cuda": True, "name": props.name,
            "total_vram_gb": round(props.total_memory / 1e9, 2),
            "free_vram_gb": round(free_vram_gb(), 2),
        }
    except Exception:
        return {"torch": True, "cuda": True}
