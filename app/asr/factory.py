"""ASR engine selection."""
from __future__ import annotations

from app.asr.base import ASREngine
from app.asr.faster_whisper_engine import FasterWhisperASR
from app.asr.transcript_file import TranscriptFileASR
from app.config.settings import ASRConfig
from app.core.errors import ConfigError


def build_asr(cfg: ASRConfig) -> ASREngine:
    # An explicit transcript always wins — if the user supplied one, running a
    # model over the same audio would be wasted work.
    if cfg.transcript_path:
        return TranscriptFileASR(cfg)
    if cfg.engine == "faster_whisper":
        return FasterWhisperASR(cfg)
    if cfg.engine == "transcript_file":
        return TranscriptFileASR(cfg)
    raise ConfigError(f"unknown ASR engine: {cfg.engine}", stage="asr",
                      action="Valid values: faster_whisper, transcript_file")
