#!/usr/bin/env python3
"""Generate real test videos in every container the spec requires.

These are genuine encoded media files, not stubs — the format matrix test is
only meaningful if ffprobe has real containers to parse.
"""
from __future__ import annotations

import sys

# Windows consoles default to a legacy codepage that cannot encode Vietnamese
# or box-drawing characters; force UTF-8 before printing anything.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError, OSError):
    pass


import subprocess
import sys
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

# container -> (video codec, audio codec, extra output args)
MATRIX: dict[str, tuple[str, str, list[str]]] = {
    "mp4":  ("libx264", "aac", []),
    "mov":  ("libx264", "aac", []),
    "mkv":  ("libx264", "aac", []),
    "webm": ("libvpx-vp9", "libopus", ["-deadline", "realtime", "-cpu-used", "8"]),
    "m4v":  ("libx264", "aac", []),
    "avi":  ("mpeg4", "libmp3lame", []),
    "flv":  ("libx264", "aac", []),
    "wmv":  ("msmpeg4v3", "wmav2", []),
    "mpg":  ("mpeg2video", "mp2", []),
    "3gp":  ("libx264", "aac", ["-profile:v", "baseline", "-level", "3.0"]),
    "ts":   ("libx264", "aac", []),
}


def make(ext: str, duration: float = 3.0, size: str = "320x240",
         fps: str = "30000/1001") -> Path | None:
    vcodec, acodec, extra = MATRIX[ext]
    out = FIXTURES / f"sample.{ext}"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}:duration={duration}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}:sample_rate=48000",
        "-c:v", vcodec, "-pix_fmt", "yuv420p",
        "-c:a", acodec, "-ac", "2", "-shortest", *extra, str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  SKIP .{ext}: {r.stderr.strip().splitlines()[-1][:90]}")
        return None
    print(f"  OK   .{ext:<5} {out.stat().st_size:>8,} bytes")
    return out


def make_invalid() -> None:
    (FIXTURES / "not_a_video.txt").write_text("this is plainly not a video file\n")
    (FIXTURES / "empty.mp4").write_bytes(b"")
    (FIXTURES / "corrupt.mp4").write_bytes(b"\x00\x01\x02garbage" * 200)
    print("  OK   invalid fixtures (text, empty, corrupt)")


def make_audio_only() -> None:
    """A file with audio but no video — must still dub (audio-only output)."""
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3:sample_rate=48000",
        "-c:a", "aac", str(FIXTURES / "audio_only.m4a"),
    ], capture_output=True)
    print("  OK   audio_only.m4a")


def make_no_audio() -> None:
    """Video with no audio stream — must fail with NO_AUDIO_STREAM."""
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(FIXTURES / "no_audio.mp4"),
    ], capture_output=True)
    print("  OK   no_audio.mp4")


def make_multi_audio() -> None:
    """Two audio tracks, the second marked default and tagged English —
    exercises stream selection."""
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=3:sample_rate=48000",
        "-f", "lavfi", "-i", "sine=frequency=880:duration=3:sample_rate=48000",
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-metadata:s:a:0", "language=fra", "-metadata:s:a:1", "language=eng",
        "-disposition:a:0", "0", "-disposition:a:1", "default",
        str(FIXTURES / "multi_audio.mkv"),
    ], capture_output=True)
    print("  OK   multi_audio.mkv")


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    print(f"Generating fixtures in {FIXTURES}")
    made = [ext for ext in MATRIX if make(ext)]
    make_invalid()
    make_audio_only()
    make_no_audio()
    make_multi_audio()
    print(f"\n{len(made)}/{len(MATRIX)} containers produced: {', '.join(made)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
