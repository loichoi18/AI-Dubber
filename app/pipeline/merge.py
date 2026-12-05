"""Transcript normalisation: merge ASR + diarization + VAD into segments."""
from __future__ import annotations

import re

from app.asr.base import ASRResult
from app.core.logging import get_logger
from app.core.models import QCFlag, Segment
from app.diarization.base import DiarizationResult
from app.vad.base import VADResult

LOW_CONFIDENCE = 0.6
MIN_SPEECH_FRACTION = 0.25       # below this, the "speech" is probably a
                                 # Whisper hallucination over music or silence
VERY_SHORT_S = 0.35


def merge_transcript(asr: ASRResult, diar: DiarizationResult,
                     vad: VADResult) -> list[Segment]:
    """Attribute every transcribed segment to a speaker and flag the doubtful."""
    log = get_logger()
    segments: list[Segment] = []
    dropped = 0

    for a in asr.segments:
        text = (a.text or "").strip()
        if not text:
            continue

        # Hallucination guard: Whisper reliably invents text over music and
        # silence. If VAD says this span is essentially non-speech, drop it.
        if vad.regions:
            fraction = vad.speech_fraction(a.start, a.end)
            if fraction < MIN_SPEECH_FRACTION:
                dropped += 1
                log.debug("transcript",
                          f"dropped likely hallucination at {a.start:.2f}s "
                          f"(speech fraction {fraction:.2f}): {text[:50]!r}")
                continue

        speaker, confidence = diar.speaker_at(a.start, a.end)
        seg = Segment(
            id=a.id, speaker=speaker, speaker_confidence=confidence,
            start=a.start, end=a.end, text_en_raw=text, words=a.words,
            asr_confidence=a.confidence,
        )

        if speaker == "SPEAKER_UNK":
            seg.flag(QCFlag.SPEAKER_UNKNOWN)
        if confidence < LOW_CONFIDENCE:
            seg.flag(QCFlag.LOW_DIARIZATION_CONF)
        if diar.quality == "low":
            seg.flag(QCFlag.LOW_DIARIZATION_CONF)
        if diar.is_overlapped(a.start, a.end):
            seg.flag(QCFlag.OVERLAP_SPEECH)
        if any(w.start is None for w in a.words):
            seg.flag(QCFlag.UNALIGNED_WORDS)
        if seg.duration_s < VERY_SHORT_S:
            seg.flag(QCFlag.VERY_SHORT_SEGMENT)

        segments.append(seg)

    if dropped:
        log.warn("transcript", f"dropped {dropped} segment(s) that fell inside "
                               f"non-speech regions (likely hallucinations)")

    segments.sort(key=lambda s: s.start)
    for i, s in enumerate(segments, start=1):
        s.id = i
    return segments


# ── English normalisation before translation ────────────────────────────────

_FILLERS = re.compile(r"\b(?:uh|um|erm|uhh|hmm)\b[,]?\s*", re.IGNORECASE)
_REPEAT = re.compile(r"\b(\w+)(\s+\1\b)+", re.IGNORECASE)
_SPACES = re.compile(r"\s{2,}")


def normalise_text(segments: list[Segment]) -> list[Segment]:
    """Produce the cleaned text that goes to translation.

    The raw ASR text is kept alongside it: when a translation looks wrong, being
    able to see exactly what the translator was given is what makes the bug
    findable.
    """
    for s in segments:
        t = s.text_en_raw
        t = _FILLERS.sub("", t)
        t = _REPEAT.sub(r"\1", t)          # stutters: "the the" → "the"
        t = _SPACES.sub(" ", t).strip()
        t = t[0].upper() + t[1:] if t else t
        s.text_en_normalised = t or s.text_en_raw
    return segments
