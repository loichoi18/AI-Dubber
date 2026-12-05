"""Thin FFmpeg/ffprobe subprocess adapter.

Direct subprocess rather than moviepy/ffmpeg-python: those wrap the same CLI,
add a failure layer, and hide FFmpeg's stderr, which is the best diagnostic
available. All calls use a list argv — never shell=True.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from app.core.errors import FFmpegError, FFmpegNotFoundError
from app.core.logging import get_logger

DEFAULT_TIMEOUT = 3600


@lru_cache(maxsize=1)
def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FFmpegNotFoundError(
            "ffmpeg executable not found on PATH",
            stage="media", component="ffmpeg",
            action=("Install FFmpeg 6+ and ensure it is on PATH. "
                    "Windows: `winget install ffmpeg`. macOS: `brew install ffmpeg`. "
                    "Debian/Ubuntu: `apt install ffmpeg`."),
        )
    return exe


@lru_cache(maxsize=1)
def ffprobe_bin() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise FFmpegNotFoundError(
            "ffprobe executable not found on PATH",
            stage="media", component="ffprobe",
            action="ffprobe ships with FFmpeg — install FFmpeg and retry.",
        )
    return exe


@lru_cache(maxsize=1)
def build_info() -> dict[str, Any]:
    """Report the FFmpeg build's licence-relevant flags.

    The licence depends on how FFmpeg was built: --enable-gpl (x264/x265) makes
    the build GPL, --enable-nonfree makes it non-redistributable. Because this
    pipeline defaults to `-c:v copy` it never encodes video, so an LGPL build is
    sufficient for the normal path.
    """
    try:
        out = subprocess.run([ffmpeg_bin(), "-version"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError, FFmpegNotFoundError):
        # `doctor` is precisely the command people run when FFmpeg is missing,
        # so reporting its absence must never itself raise.
        return {"available": False}
    gpl = "--enable-gpl" in out
    nonfree = "--enable-nonfree" in out
    version = out.splitlines()[0].split()[2] if out else "unknown"
    return {
        "available": True,
        "version": version,
        "gpl": gpl,
        "nonfree": nonfree,
        "licence": "non-redistributable" if nonfree else ("GPL" if gpl else "LGPL"),
        "has_rubberband": "--enable-librubberband" in out,
        "has_soxr": "--enable-libsoxr" in out,
    }


@lru_cache(maxsize=1)
def has_filter(name: str) -> bool:
    try:
        out = subprocess.run([ffmpeg_bin(), "-filters"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError, FFmpegNotFoundError):
        return False
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.strip())


def run(args: Sequence[str], *, timeout: int = DEFAULT_TIMEOUT,
        stage: str = "media", what: str = "ffmpeg") -> str:
    """Run an FFmpeg-family command, raising a structured error on failure."""
    argv = [str(a) for a in args]
    log = get_logger()
    log.debug(stage, f"$ {' '.join(argv[:3])} ... ({len(argv)} args)")
    try:
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired as e:
        raise FFmpegError(
            f"{what} timed out after {timeout}s",
            stage=stage, component="ffmpeg",
            action="Increase the timeout, or check whether the input is corrupt.",
        ) from e
    except OSError as e:
        raise FFmpegError(f"could not start {what}: {e}", stage=stage,
                          component="ffmpeg") from e
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-12:])
        raise FFmpegError(
            f"{what} exited {proc.returncode}",
            stage=stage, component="ffmpeg",
            context={"stderr": "\n" + tail},
            action="Read the FFmpeg stderr above — it usually names the problem.",
        )
    return proc.stdout


def ffmpeg(args: Sequence[str], **kw: Any) -> str:
    return run([ffmpeg_bin(), "-hide_banner", "-nostdin", "-y", *args], **kw)


def ffprobe_json(path: Path | str, *, extra: Sequence[str] = ()) -> dict[str, Any]:
    out = run(
        [ffprobe_bin(), "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", *extra, str(path)],
        timeout=120, stage="media", what="ffprobe",
    )
    try:
        return json.loads(out)
    except json.JSONDecodeError as e:
        raise FFmpegError(f"ffprobe returned invalid JSON: {e}",
                          stage="media", component="ffprobe",
                          input_ref=str(path)) from e


def parse_rational(value: str | None, default: float = 0.0) -> float:
    """Parse '30000/1001' → 29.97. FPS is rational; treating it as a float
    everywhere loses the exact form needed to preserve NTSC rates."""
    if not value:
        return default
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            d = float(den)
            return float(num) / d if d else default
        return float(value)
    except (ValueError, ZeroDivisionError):
        return default


def audio_duration(path: Path | str) -> float:
    """Exact duration of an audio file, in seconds."""
    out = run(
        [ffprobe_bin(), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        timeout=60, stage="media", what="ffprobe duration",
    )
    try:
        return float(out.strip())
    except ValueError:
        return 0.0
