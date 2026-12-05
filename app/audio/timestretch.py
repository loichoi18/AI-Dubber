"""Pitch-preserving time stretching.

Rubber Band gives the best speech quality but is GPL/commercial dual-licensed;
`atempo` is the permissive fallback and is good within about +/-10%. The engine
is configurable so a commercial build can avoid the GPL dependency.
"""
from __future__ import annotations

from pathlib import Path

from app.core.logging import get_logger
from app.media.ffmpeg import ffmpeg, has_filter


def available_engine(preferred: str = "rubberband") -> str:
    if preferred == "rubberband" and has_filter("rubberband"):
        return "rubberband"
    return "atempo"


def _atempo_chain(factor: float) -> str:
    """atempo accepts 0.5-2.0 per instance; chain for anything outside that."""
    parts: list[str] = []
    f = factor
    while f > 2.0:
        parts.append("atempo=2.0")
        f /= 2.0
    while f < 0.5:
        parts.append("atempo=0.5")
        f /= 0.5
    parts.append(f"atempo={f:.6f}")
    return ",".join(parts)


def time_stretch(src: Path, dst: Path, factor: float,
                 engine: str = "rubberband") -> Path:
    """Change speed by `factor` (>1 = faster/shorter) without changing pitch."""
    log = get_logger()
    if abs(factor - 1.0) < 1e-3:
        if src != dst:
            dst.write_bytes(src.read_bytes())
        return dst

    eng = available_engine(engine)
    if eng == "rubberband":
        # pitch=1 keeps formants where they are; without it a stretched voice
        # sounds like a different person.
        filt = f"rubberband=tempo={factor:.6f}:pitch=1:formant=preserved"
    else:
        filt = _atempo_chain(factor)

    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg(["-i", str(src), "-filter:a", filt, "-c:a", "pcm_s16le", str(dst)],
           stage="timing", what=f"time stretch ({eng})")
    log.debug("timing", f"stretched {src.name} by {factor:.3f} using {eng}")
    return dst
