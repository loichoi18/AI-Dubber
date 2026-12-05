"""ASR interface and result types."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.models import Word


class ASRSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)
    confidence: float | None = None
    no_speech_prob: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


class ASRResult(BaseModel):
    engine: str
    model: str = ""
    language: str = "en"
    language_probability: float | None = None
    duration_s: float = 0.0
    segments: list[ASRSegment] = Field(default_factory=list)
    device: str = "cpu"

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    @property
    def has_word_timestamps(self) -> bool:
        return any(s.words for s in self.segments)


class ASREngine(ABC):
    name: str = "base"

    @abstractmethod
    def transcribe(self, audio_path: Path) -> ASRResult:
        ...
