"""Speaker diarization interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field


class SpeakerTurn(BaseModel):
    speaker: str
    start: float
    end: float
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlaps(self, start: float, end: float) -> float:
        return max(0.0, min(self.end, end) - max(self.start, start))


class DiarizationResult(BaseModel):
    engine: str
    turns: list[SpeakerTurn] = Field(default_factory=list)
    num_speakers: int = 0
    overlap_regions: list[tuple[float, float]] = Field(default_factory=list)
    quality: str = "unknown"      # "high" | "low" — drives QC flagging

    def speaker_at(self, start: float, end: float) -> tuple[str, float]:
        """Attribute a time span to a speaker by maximum overlap.

        Returns (speaker_id, confidence) where confidence is the fraction of
        the span covered by the winning speaker.
        """
        span = end - start
        if span <= 0 or not self.turns:
            return "SPEAKER_UNK", 0.0
        totals: dict[str, float] = {}
        for t in self.turns:
            ov = t.overlaps(start, end)
            if ov > 0:
                totals[t.speaker] = totals.get(t.speaker, 0.0) + ov
        if not totals:
            return "SPEAKER_UNK", 0.0
        best = max(totals, key=totals.get)
        return best, min(1.0, totals[best] / span)

    def is_overlapped(self, start: float, end: float,
                      min_ratio: float = 0.2) -> bool:
        span = end - start
        if span <= 0:
            return False
        for a, b in self.overlap_regions:
            if max(0.0, min(b, end) - max(a, start)) / span >= min_ratio:
                return True
        return False


class DiarizationEngine(ABC):
    name = "base"

    @abstractmethod
    def diarize(self, audio_path: Path) -> DiarizationResult:
        ...
