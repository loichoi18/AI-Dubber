"""Audio array I/O helpers built on soundfile + numpy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from app.core.errors import MixingError


def read(path: Path | str, *, mono: bool = False,
         dtype: str = "float32") -> tuple[np.ndarray, int]:
    """Read an audio file. Returns (samples, sample_rate).

    Shape is (n,) when mono, else (n, channels).
    """
    try:
        data, sr = sf.read(str(path), dtype=dtype, always_2d=False)
    except (RuntimeError, OSError) as e:
        raise MixingError(f"could not read audio file {Path(path).name}: {e}",
                          stage="audio", component="io",
                          input_ref=str(path)) from e
    if mono and data.ndim == 2:
        data = data.mean(axis=1)
    return data, sr


def write(path: Path | str, data: np.ndarray, sr: int,
          subtype: str = "PCM_24") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(str(p), data, sr, subtype=subtype)
    except (RuntimeError, OSError) as e:
        raise MixingError(f"could not write audio file {p.name}: {e}",
                          stage="audio", component="io") from e
    return p


def to_stereo(data: np.ndarray) -> np.ndarray:
    if data.ndim == 1:
        return np.stack([data, data], axis=1)
    if data.shape[1] == 1:
        return np.repeat(data, 2, axis=1)
    return data[:, :2]


def rms(data: np.ndarray) -> float:
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))


def peak(data: np.ndarray) -> float:
    return float(np.max(np.abs(data))) if data.size else 0.0


def db(x: float) -> float:
    return 20.0 * np.log10(max(x, 1e-12))


def silence(duration_s: float, sr: int, channels: int = 2) -> np.ndarray:
    n = int(round(duration_s * sr))
    return np.zeros((n, channels), dtype=np.float32) if channels > 1 \
        else np.zeros(n, dtype=np.float32)


def resample_to(data: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Polyphase resample. Used only where FFmpeg is not already in the path."""
    if src_sr == dst_sr:
        return data
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(src_sr), int(dst_sr))
    up, down = dst_sr // g, src_sr // g
    axis = 0
    return resample_poly(data, up, down, axis=axis).astype(np.float32)
