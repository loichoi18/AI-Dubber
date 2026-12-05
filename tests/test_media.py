"""Media layer: format matrix, negative cases, stream selection, muxing."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.core.errors import (NoAudioStreamError, UnsupportedMediaError)
from app.media.ffmpeg import parse_rational
from app.media.mux import plan_output
from app.media.probe import probe, select_audio_stream

CONTAINERS = ["mp4", "mov", "mkv", "webm", "m4v", "avi", "flv", "wmv",
              "mpg", "3gp", "ts"]


@pytest.mark.parametrize("ext", CONTAINERS)
def test_every_container_is_parsed(fixtures: Path, ext: str) -> None:
    """Support must come from ffprobe, never from a file-extension check."""
    path = fixtures / f"sample.{ext}"
    if not path.exists():
        pytest.skip(f"fixture .{ext} was not produced by this FFmpeg build")
    media = probe(path)
    assert media.is_supported
    assert media.duration_s > 0
    assert media.audio_streams, f".{ext} should expose an audio stream"
    assert media.video_streams, f".{ext} should expose a video stream"
    assert media.primary_video.resolution.width == 320


def test_ntsc_framerate_is_preserved(fixtures: Path) -> None:
    media = probe(fixtures / "sample.mp4")
    assert media.primary_video.fps == pytest.approx(29.97, abs=0.01)
    assert "/" in media.primary_video.fps_exact


@pytest.mark.parametrize("name,exc", [
    ("not_a_video.txt", UnsupportedMediaError),
    ("empty.mp4", UnsupportedMediaError),
    ("corrupt.mp4", UnsupportedMediaError),
    ("no_audio.mp4", NoAudioStreamError),
])
def test_invalid_inputs_fail_with_actionable_errors(fixtures, name, exc) -> None:
    with pytest.raises(exc) as ei:
        probe(fixtures / name)
    assert ei.value.action, "every error must suggest an action"
    assert ei.value.stage == "media"


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedMediaError):
        probe(tmp_path / "nope.mp4")


def test_multi_audio_selection_prefers_default(fixtures: Path) -> None:
    media = probe(fixtures / "multi_audio.mkv")
    assert len(media.audio_streams) == 2
    assert media.selected_audio_reason
    chosen = media.selected_audio
    assert chosen is not None and chosen.is_default


def test_audio_stream_override(fixtures: Path) -> None:
    media = probe(fixtures / "multi_audio.mkv")
    other = [s.index for s in media.audio_streams
             if s.index != media.selected_audio_index][0]
    idx, reason = select_audio_stream(media.audio_streams, other)
    assert idx == other
    assert "requested" in reason


def test_bad_audio_stream_override_raises(fixtures: Path) -> None:
    media = probe(fixtures / "multi_audio.mkv")
    with pytest.raises(UnsupportedMediaError):
        select_audio_stream(media.audio_streams, 99)


def test_cover_art_is_not_treated_as_video(fixtures: Path) -> None:
    media = probe(fixtures / "audio_only.m4a")
    assert media.video_streams == []
    assert media.audio_streams


def test_parse_rational() -> None:
    assert parse_rational("30000/1001") == pytest.approx(29.97, abs=0.01)
    assert parse_rational("25/1") == 25.0
    assert parse_rational("0/0", default=1.0) == 1.0
    assert parse_rational(None, default=7.0) == 7.0


def test_mux_plan_copies_compatible_codecs(fixtures, config) -> None:
    media = probe(fixtures / "sample.mkv")          # h264 in matroska
    copy, reason = plan_output(media, Path("out.mp4"), config.media)
    assert copy is True and "h264" in reason


def test_mux_plan_detects_incompatible_codec(fixtures, config) -> None:
    media = probe(fixtures / "sample.webm")         # vp9
    copy, _ = plan_output(media, Path("out.webm"), config.media)
    assert copy is True
    media.video_streams[0].codec = "prores"
    copy, reason = plan_output(media, Path("out.mp4"), config.media)
    assert copy is False and "prores" in reason


def test_mkv_accepts_anything(fixtures, config) -> None:
    media = probe(fixtures / "sample.mp4")
    media.video_streams[0].codec = "exotic_codec"
    copy, _ = plan_output(media, Path("out.mkv"), config.media)
    assert copy is True
