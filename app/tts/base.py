"""Vendor-neutral TTS interface.

The pipeline must never be tightly coupled to one vendor, so every engine
exposes exactly this:

    engine.generate(text=..., voice_id=..., output_path=..., pace=...)

`pace` is first-class rather than an afterthought because synthesis-time rate
control is the cheapest, highest-quality timing lever available — far better
than stretching the audio afterwards.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from app.core.models import Gender


@dataclass
class Voice:
    id: str
    gender: Gender = Gender.UNKNOWN
    pitch_band: str = "mid"          # "low" | "mid" | "high"
    region: str | None = None        # "north" | "central" | "south"
    label: str | None = None
    engine_params: dict = field(default_factory=dict)


@dataclass
class TTSResult:
    path: Path
    duration_s: float
    engine: str
    voice_id: str
    pace: float = 1.0
    characters: int = 0


class TTSEngine(ABC):
    name: str = "base"
    supports_pace: bool = False      # native rate control at synthesis time
    native_sample_rate: int = 24000

    @abstractmethod
    def generate(self, text: str, voice_id: str, output_path: Path,
                 *, pace: float = 1.0, pitch: float = 0.0) -> TTSResult:
        """Synthesise `text` to `output_path`. Must raise TTSError on failure —
        never return silence, because silent output would be indistinguishable
        from a successfully dubbed pause."""

    @abstractmethod
    def list_voices(self) -> list[Voice]:
        ...

    def close(self) -> None:
        return None

    # ── shared helpers ──
    @staticmethod
    def _measure(path: Path) -> float:
        from app.media.ffmpeg import audio_duration
        return audio_duration(path)

    @staticmethod
    def _validate(path: Path, text: str, engine: str, voice_id: str) -> None:
        from app.core.errors import TTSError
        if not path.exists() or path.stat().st_size < 128:
            raise TTSError(
                "synthesis produced no audio",
                stage="tts", component=engine,
                context={"voice": voice_id, "text": text[:60]},
                action="Check the voice id is valid for this engine.",
            )
