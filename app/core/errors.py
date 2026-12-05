"""Structured, actionable exceptions.

Every error carries stage, component, input, cause and a suggested action, so a
failure message tells the user what to do rather than just what broke.
"""
from __future__ import annotations

from typing import Any


class DubbingError(Exception):
    """Base for all pipeline errors. Never raise bare Exception in this codebase."""

    code: str = "DUBBING_ERROR"

    def __init__(
        self,
        cause: str,
        *,
        stage: str | None = None,
        component: str | None = None,
        input_ref: str | None = None,
        action: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.cause = cause
        self.stage = stage
        self.component = component
        self.input_ref = input_ref
        self.action = action
        self.context = context or {}
        super().__init__(self.render())

    def render(self) -> str:
        lines = [f"\n{self.code}", ""]
        if self.stage:
            lines.append(f"Stage:     {self.stage}")
        if self.component:
            lines.append(f"Component: {self.component}")
        if self.input_ref:
            lines.append(f"Input:     {self.input_ref}")
        for k, v in self.context.items():
            lines.append(f"{k.capitalize() + ':':10} {v}")
        lines += ["", "Cause:", f"  {self.cause}"]
        if self.action:
            lines += ["", "Action:", f"  {self.action}"]
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "stage": self.stage,
            "component": self.component,
            "input": self.input_ref,
            "cause": self.cause,
            "action": self.action,
            "context": self.context,
        }


# ── media ───────────────────────────────────────────────────────────────────

class MediaError(DubbingError):
    code = "MEDIA_ERROR"


class UnsupportedMediaError(MediaError):
    code = "UNSUPPORTED_MEDIA"


class NoAudioStreamError(MediaError):
    code = "NO_AUDIO_STREAM"


class FFmpegError(MediaError):
    code = "FFMPEG_ERROR"


class FFmpegNotFoundError(MediaError):
    code = "FFMPEG_NOT_FOUND"


# ── engines ─────────────────────────────────────────────────────────────────

class EngineError(DubbingError):
    code = "ENGINE_ERROR"


class EngineUnavailableError(EngineError):
    """An engine's dependency or credentials are missing.

    Raised rather than silently degrading, so the user is told exactly which
    package to install or which key to set.
    """

    code = "ENGINE_UNAVAILABLE"


class ASRError(EngineError):
    code = "ASR_ERROR"


class DiarizationError(EngineError):
    code = "DIARIZATION_ERROR"


class AlignmentError(EngineError):
    code = "ALIGNMENT_ERROR"


class TranslationError(EngineError):
    code = "TRANSLATION_ERROR"


class TTSError(EngineError):
    code = "TTS_ERROR"


# ── pipeline ────────────────────────────────────────────────────────────────

class ConfigError(DubbingError):
    code = "CONFIG_ERROR"


class CheckpointError(DubbingError):
    code = "CHECKPOINT_ERROR"


class TimingError(DubbingError):
    code = "TIMING_ERROR"


class MixingError(DubbingError):
    code = "MIXING_ERROR"
