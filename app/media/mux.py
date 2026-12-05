"""Final video assembly.

Default is `-c:v copy` — the picture is unchanged by dubbing, so re-encoding a
1-hour 1080p video costs 15-40 minutes and loses quality for zero benefit.
Re-encoding requires an explicit reason and is always logged.
"""
from __future__ import annotations

from pathlib import Path

from app.config.settings import MediaConfig
from app.core.errors import FFmpegError
from app.core.logging import get_logger
from app.core.models import MediaInfo
from app.media.ffmpeg import ffmpeg, ffprobe_json

# Which video codecs each container can legally hold.
CONTAINER_CODECS: dict[str, set[str]] = {
    "mp4": {"h264", "hevc", "av1", "mpeg4", "mjpeg", "vp9"},
    "m4v": {"h264", "hevc", "mpeg4"},
    "mov": {"h264", "hevc", "prores", "dnxhd", "mjpeg", "av1", "mpeg4"},
    "mkv": set(),        # empty set == accepts anything
    "webm": {"vp8", "vp9", "av1"},
}


def plan_output(media: MediaInfo, out_path: Path,
                cfg: MediaConfig) -> tuple[bool, str]:
    """Decide whether the video stream can be copied. Returns (copy, reason)."""
    ext = out_path.suffix.lstrip(".").lower() or cfg.output_format
    vid = media.primary_video
    if vid is None:
        return True, "no video stream — audio-only output"
    allowed = CONTAINER_CODECS.get(ext)
    if allowed is None:
        return True, f"unknown container '{ext}' — attempting stream copy"
    if not allowed:
        return True, f"{ext} accepts any codec"
    if vid.codec in allowed:
        return True, f"{vid.codec} is valid in {ext}"
    return False, (f"{vid.codec} cannot be stored in {ext} — re-encode required")


def mux(media: MediaInfo, audio_path: Path, out_path: Path,
        cfg: MediaConfig) -> Path:
    """Combine the original video bitstream with the new Vietnamese audio."""
    log = get_logger()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    can_copy, reason = plan_output(media, out_path, cfg)

    if not can_copy and not cfg.allow_video_reencode:
        raise FFmpegError(
            reason, stage="video", component="mux", input_ref=media.path,
            action=(f"Either output to .mkv (accepts any codec), or set "
                    f"media.allow_video_reencode: true to re-encode "
                    f"(slow, and it degrades the picture)."),
        )

    args: list[str] = ["-i", media.path, "-i", str(audio_path)]
    has_video = media.primary_video is not None

    if has_video:
        args += ["-map", "0:v:0"]
    args += ["-map", "1:a:0"]

    if has_video:
        if can_copy:
            args += ["-c:v", "copy"]
            log.info("video", f"copying video stream unchanged ({reason})")
        else:
            args += ["-c:v", "libx264", "-crf", str(cfg.reencode_crf),
                     "-preset", cfg.reencode_preset]
            log.warn("video", f"RE-ENCODING video: {reason}")

    args += ["-c:a", cfg.audio_codec, "-b:a", cfg.audio_bitrate,
             "-ar", str(cfg.master_sample_rate), "-ac", str(cfg.master_channels)]

    if cfg.preserve_metadata:
        args += ["-map_metadata", "0"]
    if out_path.suffix.lower() in {".mp4", ".m4v", ".mov"} and cfg.faststart:
        args += ["-movflags", "+faststart"]

    # Guards against a generated track slightly longer than the picture. With
    # absolute anchoring this should never actually truncate anything.
    args += ["-shortest", str(out_path)]

    ffmpeg(args, stage="video", what="final mux")

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise FFmpegError("mux produced an empty file", stage="video",
                          component="mux", input_ref=str(out_path))
    _verify(media, out_path, can_copy)
    return out_path


def _verify(media: MediaInfo, out_path: Path, copied: bool) -> None:
    """Assert the output preserved what it was supposed to preserve."""
    log = get_logger()
    try:
        data = ffprobe_json(out_path)
    except Exception:
        log.warn("video", "could not verify output with ffprobe")
        return
    fmt = data.get("format", {})
    out_dur = float(fmt.get("duration") or 0.0)
    drift = abs(out_dur - media.duration_s)
    if media.duration_s and drift > 0.5:
        log.warn("video", f"output duration {out_dur:.2f}s differs from source "
                          f"{media.duration_s:.2f}s by {drift:.2f}s")
    src = media.primary_video
    if not src:
        return
    for s in data.get("streams", []):
        if s.get("codec_type") != "video":
            continue
        if copied and s.get("codec_name") != src.codec:
            log.warn("video", f"codec changed: {src.codec} → {s.get('codec_name')}")
        w, h = int(s.get("width") or 0), int(s.get("height") or 0)
        if (w, h) != (src.resolution.width, src.resolution.height):
            log.warn("video", f"resolution changed: {src.resolution} → {w}x{h}")
        else:
            log.info("video", f"preserved {src.resolution} "
                              f"{src.codec} @ {src.fps:.3f}fps")
        break
