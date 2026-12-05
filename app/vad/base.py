"""Voice activity detection interface.

VAD's real job in this pipeline is not segmentation (forced alignment does that
better) — it is hallucination suppression. Whisper reliably invents text over
music and silence; marking non-speech regions lets those inventions be
discarded.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field


class SpeechRegion(BaseModel):
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlaps(self, start: float, end: float) -> float:
        """Seconds of overlap with [start, end)."""
        return max(0.0, min(self.end, end) - max(self.start, start))


class VADResult(BaseModel):
    engine: str
    regions: list[SpeechRegion] = Field(default_factory=list)
    total_speech_s: float = 0.0
    total_duration_s: float = 0.0

    @property
    def speech_ratio(self) -> float:
        return self.total_speech_s / self.total_duration_s if self.total_duration_s else 0.0

    def speech_fraction(self, start: float, end: float) -> float:
        """What fraction of [start, end) is speech? Used to reject segments
        that fall entirely inside silence."""
        span = end - start
        if span <= 0:
            return 0.0
        covered = sum(r.overlaps(start, end) for r in self.regions)
        return min(1.0, covered / span)


class VADEngine(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, audio_path: Path) -> VADResult:
        ...

    @staticmethod
    def merge(regions: list[SpeechRegion], min_silence_s: float,
              min_speech_s: float, pad_s: float,
              total_s: float) -> list[SpeechRegion]:
        """Merge near-adjacent regions, drop short blips, apply padding."""
        if not regions:
            return []
        regions = sorted(regions, key=lambda r: r.start)
        merged = [regions[0]]
        for r in regions[1:]:
            if r.start - merged[-1].end <= min_silence_s:
                merged[-1] = SpeechRegion(start=merged[-1].start,
                                          end=max(merged[-1].end, r.end))
            else:
                merged.append(r)
        out: list[SpeechRegion] = []
        for r in merged:
            if r.duration < min_speech_s:
                continue
            out.append(SpeechRegion(start=max(0.0, r.start - pad_s),
                                    end=min(total_s, r.end + pad_s)))
        return out
