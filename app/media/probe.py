"""Media ingestion — format-agnostic.

Support is decided by "ffprobe parsed it AND it has an audio stream", never by
file extension. That is what makes the 12+ listed containers work without a
single per-format branch.
"""
from __future__ import annotations

from pathlib import Path

from app.core.errors import NoAudioStreamError, UnsupportedMediaError
from app.core.logging import get_logger
from app.core.models import AudioStream, MediaInfo, Resolution, VideoStream
from app.media.ffmpeg import ffprobe_json, parse_rational

# Informational only — used for friendlier messages, never for gating.
COMMON_VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv",
    ".mpeg", ".mpg", ".3gp", ".ts", ".m2ts", ".mts", ".ogv", ".asf", ".vob",
}

_ENGLISH = {"eng", "en", "english"}


def probe(path: Path | str) -> MediaInfo:
    """Inspect a media file and decide whether the pipeline can process it."""
    p = Path(path)
    log = get_logger()

    if not p.exists():
        raise UnsupportedMediaError(
            f"file does not exist: {p}", stage="media", component="probe",
            input_ref=str(p), action="Check the path and try again.",
        )
    if p.is_dir():
        raise UnsupportedMediaError(
            f"path is a directory, not a file: {p}", stage="media",
            component="probe", input_ref=str(p),
            action="Pass a single video file.",
        )
    if p.stat().st_size == 0:
        raise UnsupportedMediaError(
            "file is empty (0 bytes)", stage="media", component="probe",
            input_ref=str(p), action="The file is likely a failed download.",
        )

    try:
        data = ffprobe_json(p)
    except Exception as e:
        raise UnsupportedMediaError(
            f"ffprobe could not parse this file: {e}",
            stage="media", component="probe", input_ref=str(p),
            action=("The container or codec is not supported by your FFmpeg "
                    "build, or the file is corrupt. Run "
                    "`python -m app inspect <file>` for detail."),
        ) from e

    fmt = data.get("format", {}) or {}
    streams = data.get("streams", []) or []

    video_streams: list[VideoStream] = []
    audio_streams: list[AudioStream] = []

    for s in streams:
        kind = s.get("codec_type")
        if kind == "video":
            # Cover art in an audio container appears as a video stream with a
            # tiny frame count; exclude it so an MP3 is not treated as video.
            if s.get("disposition", {}).get("attached_pic"):
                continue
            video_streams.append(VideoStream(
                index=s.get("index", 0),
                codec=s.get("codec_name", "unknown"),
                profile=s.get("profile"),
                resolution=Resolution(width=int(s.get("width") or 0),
                                      height=int(s.get("height") or 0)),
                fps=parse_rational(s.get("r_frame_rate"), 0.0),
                fps_exact=s.get("r_frame_rate") or "0/1",
                duration_s=float(s.get("duration") or fmt.get("duration") or 0.0),
                pix_fmt=s.get("pix_fmt"),
                bit_depth=int(s["bits_per_raw_sample"]) if s.get("bits_per_raw_sample") else None,
                is_hdr=_is_hdr(s),
            ))
        elif kind == "audio":
            tags = s.get("tags", {}) or {}
            audio_streams.append(AudioStream(
                index=s.get("index", 0),
                codec=s.get("codec_name", "unknown"),
                sample_rate=int(s.get("sample_rate") or 0),
                channels=int(s.get("channels") or 0),
                channel_layout=s.get("channel_layout"),
                language=(tags.get("language") or tags.get("LANGUAGE")),
                is_default=bool(s.get("disposition", {}).get("default")),
                title=tags.get("title"),
                duration_s=float(s.get("duration") or fmt.get("duration") or 0.0),
            ))

    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0 and video_streams:
        duration = video_streams[0].duration_s

    info = MediaInfo(
        path=str(p),
        container=fmt.get("format_name", "unknown"),
        size_bytes=int(fmt.get("size") or p.stat().st_size),
        duration_s=duration,
        video_streams=video_streams,
        audio_streams=audio_streams,
        has_chapters=bool(data.get("chapters")),
    )

    if not audio_streams:
        raise NoAudioStreamError(
            "the file contains no audio stream",
            stage="media", component="probe", input_ref=str(p),
            context={"container": info.container,
                     "video streams": len(video_streams)},
            action=("A dubbing pipeline needs speech to work from. Check you "
                    "passed the right file, or supply one with audio."),
        )

    idx, reason = select_audio_stream(audio_streams)
    info.selected_audio_index = idx
    info.selected_audio_reason = reason

    if duration <= 0:
        info.is_supported = False
        info.unsupported_reason = "duration could not be determined"

    log.info("media", f"{p.name}: {info.container}, {duration:.1f}s, "
                      f"{len(video_streams)}v/{len(audio_streams)}a")
    if len(audio_streams) > 1:
        log.info("media", f"selected audio stream {idx} ({reason})")
    return info


def select_audio_stream(streams: list[AudioStream],
                        override: int | None = None) -> tuple[int, str]:
    """Pick the dialogue track.

    Silently taking stream 0 is a bug waiting to happen on a film with a
    commentary track, so the choice is explicit and always logged.
    """
    if override is not None:
        for s in streams:
            if s.index == override:
                return override, "explicitly requested via --audio-stream"
        raise UnsupportedMediaError(
            f"audio stream {override} does not exist",
            stage="media", component="probe",
            context={"available": [s.index for s in streams]},
            action="Run `python -m app inspect <file>` to list the streams.",
        )
    for s in streams:
        if s.is_default:
            return s.index, "default disposition"
    for s in streams:
        if (s.language or "").lower() in _ENGLISH:
            return s.index, "English language tag"
    best = max(streams, key=lambda s: s.channels)
    if best.channels > streams[0].channels:
        return best.index, f"highest channel count ({best.channels})"
    return streams[0].index, "first audio stream (no better signal)"


def _is_hdr(stream: dict) -> bool:
    tf = (stream.get("color_transfer") or "").lower()
    return tf in {"smpte2084", "arib-std-b67"}
