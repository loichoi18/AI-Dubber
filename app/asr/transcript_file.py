"""Import an existing transcript instead of running ASR.

This is a real feature, not a test stub: plenty of source material already ships
with accurate subtitles, and re-transcribing it wastes GPU time and introduces
errors that were not there. It also gives an offline path on machines that
cannot download Whisper weights.

Accepts SRT, WebVTT, and this pipeline's own asr.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.asr.base import ASREngine, ASRResult, ASRSegment
from app.config.settings import ASRConfig
from app.core.errors import ASRError
from app.core.logging import get_logger
from app.core.models import Word

_TS = re.compile(
    r"(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{1,3})"
)
_ARROW = re.compile(r"\s*-->\s*")
_TAGS = re.compile(r"<[^>]+>")


def parse_timestamp(text: str) -> float:
    m = _TS.search(text)
    if not m:
        raise ValueError(f"unparseable timestamp: {text!r}")
    return (int(m["h"]) * 3600 + int(m["m"]) * 60 + int(m["s"])
            + int(m["ms"].ljust(3, "0")) / 1000.0)


def parse_srt_vtt(text: str) -> list[ASRSegment]:
    """Parse SRT or WebVTT. Both are cue blocks separated by blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"^WEBVTT.*?\n\n", "", text, flags=re.S)
    segments: list[ASRSegment] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if ts_idx is None:
            continue
        try:
            start_raw, end_raw = _ARROW.split(lines[ts_idx], maxsplit=1)
            start = parse_timestamp(start_raw)
            end = parse_timestamp(end_raw)
        except ValueError:
            continue
        body = " ".join(lines[ts_idx + 1:]).strip()
        body = _TAGS.sub("", body).strip()
        if not body or end <= start:
            continue
        segments.append(ASRSegment(id=len(segments) + 1, start=start,
                                   end=end, text=body))
    return segments


class TranscriptFileASR(ASREngine):
    """Load segments from an existing subtitle or transcript file."""
    name = "transcript_file"

    def __init__(self, cfg: ASRConfig) -> None:
        self.cfg = cfg

    def transcribe(self, audio_path: Path) -> ASRResult:
        log = get_logger()
        if not self.cfg.transcript_path:
            raise ASRError(
                "asr.engine is 'transcript_file' but no transcript was given",
                stage="asr", component="transcript_file",
                action="Pass --transcript path/to/subtitles.srt",
            )
        p = Path(self.cfg.transcript_path)
        if not p.exists():
            raise ASRError(
                f"transcript file not found: {p}",
                stage="asr", component="transcript_file", input_ref=str(p),
                action="Check the --transcript path.",
            )

        raw = p.read_text(encoding="utf-8-sig", errors="replace")
        suffix = p.suffix.lower()

        if suffix == ".json":
            segments = self._from_json(raw, p)
        elif suffix in (".srt", ".vtt", ".webvtt", ".txt"):
            segments = parse_srt_vtt(raw)
        else:
            segments = parse_srt_vtt(raw)   # try cue parsing regardless

        if not segments:
            raise ASRError(
                f"no usable cues found in {p.name}",
                stage="asr", component="transcript_file", input_ref=str(p),
                action=("Supported formats are SRT, WebVTT, and this "
                        "pipeline's own asr.json."),
            )

        from app.media.ffmpeg import audio_duration
        try:
            dur = audio_duration(audio_path)
        except Exception:
            dur = max(s.end for s in segments)

        log.info("asr", f"imported {len(segments)} segments from {p.name} "
                        f"(no ASR model was run)")
        return ASRResult(engine=self.name, model=p.name,
                         language=self.cfg.language, duration_s=dur,
                         segments=segments, device="none")

    @staticmethod
    def _from_json(raw: str, p: Path) -> list[ASRSegment]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ASRError(f"{p.name} is not valid JSON: {e}", stage="asr",
                           component="transcript_file", input_ref=str(p)) from e
        items = data.get("segments", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ASRError(f"{p.name} has no 'segments' list", stage="asr",
                           component="transcript_file", input_ref=str(p))
        out: list[ASRSegment] = []
        for i, s in enumerate(items, start=1):
            try:
                words = [Word(**w) for w in s.get("words", []) or []]
                out.append(ASRSegment(
                    id=s.get("id", i), start=float(s["start"]),
                    end=float(s["end"]),
                    text=(s.get("text") or s.get("english") or "").strip(),
                    words=words, confidence=s.get("confidence"),
                ))
            except (KeyError, TypeError, ValueError):
                continue
        return out
