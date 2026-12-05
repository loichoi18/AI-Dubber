"""Audio extraction — produces two canonical representations.

  analysis.wav  16 kHz mono  s16  — VAD / ASR / diarization all want this, and
                                    feeding them 48 kHz just makes three
                                    libraries each resample it themselves.
  master.wav    48 kHz stereo s24 — separation, mixing, output. Analysis
                                    quality and output quality are different
                                    problems; downmixing the output to 16 kHz
                                    would be audible.
"""
from __future__ import annotations

from pathlib import Path

from app.config.settings import MediaConfig
from app.core.logging import get_logger
from app.core.models import MediaInfo
from app.media.ffmpeg import ffmpeg


def extract_audio(media: MediaInfo, out_dir: Path,
                  cfg: MediaConfig) -> tuple[Path, Path]:
    """Extract analysis and master audio. Returns (analysis, master)."""
    log = get_logger()
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis = out_dir / "analysis.wav"
    master = out_dir / "master.wav"
    stream = f"0:{media.selected_audio_index}"

    log.info("media", f"extracting audio stream {media.selected_audio_index} "
                      f"→ {cfg.analysis_sample_rate//1000}kHz mono + "
                      f"{cfg.master_sample_rate//1000}kHz stereo")

    # One decode pass, two outputs — cheaper than invoking ffmpeg twice, and
    # soxr keeps the resampling transparent.
    ffmpeg([
        "-i", media.path,
        "-map", stream, "-vn",
        "-af", f"aresample=resampler=soxr:precision=28",
        "-ar", str(cfg.analysis_sample_rate), "-ac", str(cfg.analysis_channels),
        "-c:a", "pcm_s16le", str(analysis),
        "-map", stream, "-vn",
        "-af", f"aresample=resampler=soxr:precision=28",
        "-ar", str(cfg.master_sample_rate), "-ac", str(cfg.master_channels),
        "-c:a", "pcm_s24le", str(master),
    ], stage="media", what="audio extraction")

    for p in (analysis, master):
        if not p.exists() or p.stat().st_size == 0:
            from app.core.errors import FFmpegError
            raise FFmpegError(
                f"extraction produced an empty file: {p.name}",
                stage="media", component="extract", input_ref=media.path,
                action="The selected audio stream may be empty or corrupt.",
            )
    return analysis, master


def extract_window(src: Path, out: Path, start: float, duration: float,
                   sample_rate: int = 48000, channels: int = 2) -> Path:
    """Cut a window out of an audio file — used by the separation probe."""
    ffmpeg([
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le", str(out),
    ], stage="media", what="window extraction")
    return out
