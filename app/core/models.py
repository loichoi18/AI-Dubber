"""Canonical domain models — the contract between every pipeline stage.

Implements the schema specified in Phase 1 §G. Two invariants are enforced here
rather than by convention:

  1. Segment timing is anchored to ABSOLUTE source timestamps. Durations are
     never chained, so cumulative drift is structurally impossible.
  2. Speaker relationships are DIRECTIONAL. Vietnamese pronoun choice is
     asymmetric (a junior says em/anh, the senior says tôi/em back), so a
     symmetric table would be wrong.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ════════════════════════════════════════════════════════════ media ═════════

class Resolution(BaseModel):
    width: int
    height: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


class VideoStream(BaseModel):
    index: int
    codec: str
    profile: str | None = None
    resolution: Resolution
    fps: float
    fps_exact: str = "0/1"          # rational form, e.g. "30000/1001"
    duration_s: float = 0.0
    pix_fmt: str | None = None
    bit_depth: int | None = None
    is_hdr: bool = False


class AudioStream(BaseModel):
    index: int
    codec: str
    sample_rate: int
    channels: int
    channel_layout: str | None = None
    language: str | None = None
    is_default: bool = False
    title: str | None = None
    duration_s: float = 0.0


class MediaInfo(BaseModel):
    schema_version: str = SCHEMA_VERSION
    path: str
    container: str
    size_bytes: int = 0
    duration_s: float
    video_streams: list[VideoStream] = Field(default_factory=list)
    audio_streams: list[AudioStream] = Field(default_factory=list)
    selected_audio_index: int = 0
    selected_audio_reason: str = ""
    has_chapters: bool = False
    is_supported: bool = True
    unsupported_reason: str | None = None

    @property
    def primary_video(self) -> VideoStream | None:
        return self.video_streams[0] if self.video_streams else None

    @property
    def selected_audio(self) -> AudioStream | None:
        for s in self.audio_streams:
            if s.index == self.selected_audio_index:
                return s
        return self.audio_streams[0] if self.audio_streams else None

    def summary(self) -> dict:
        v, a = self.primary_video, self.selected_audio
        return {
            "input": self.path,
            "container": self.container,
            "video_codec": v.codec if v else None,
            "audio_codec": a.codec if a else None,
            "duration": round(self.duration_s, 2),
            "fps": round(v.fps, 3) if v else None,
            "resolution": [v.resolution.width, v.resolution.height] if v else None,
            "audio_streams": len(self.audio_streams),
            "video_streams": len(self.video_streams),
            "sample_rate": a.sample_rate if a else None,
            "channels": a.channels if a else None,
        }


# ═══════════════════════════════════════════════════════ separation ═════════

class SeparationOption(str, Enum):
    A_REPLACE_ALL = "A_replace_all"      # no meaningful background → replace track
    C_SEPARATE_REMIX = "C_separate_remix"  # music/SFX present → separate and remix


class SeparationDecision(BaseModel):
    option: SeparationOption
    background_energy_ratio: float = 0.0
    threshold: float = 0.10
    probe_window_s: float = 30.0
    rationale: str = ""
    vocals_path: str | None = None
    background_path: str | None = None
    engine: str = "none"


# ═════════════════════════════════════════════════════════ speakers ═════════

class Gender(str, Enum):
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class Speaker(BaseModel):
    id: str
    display_name: str | None = None
    inferred_gender: Gender = Gender.UNKNOWN
    gender_confidence: float = Field(0.0, ge=0.0, le=1.0)
    mean_f0_hz: float | None = None
    inferred_age_band: str | None = None
    role: str | None = None
    evidence: str | None = None
    total_speech_s: float = 0.0
    segment_count: int = 0


Register = Literal[
    "intimate", "casual", "neutral", "polite",
    "polite_deferential", "formal", "hostile",
]


class Relationship(BaseModel):
    """DIRECTIONAL: how `from_speaker` addresses `to_speaker` in Vietnamese."""
    from_speaker: str
    to_speaker: str
    self_pronoun: str = "tôi"
    address_pronoun: str = "anh"
    tone_register: Register = "neutral"
    sentence_final_particle: str | None = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    rationale: str | None = None
    manually_overridden: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return (self.from_speaker, self.to_speaker)


class SpeakerTable(BaseModel):
    """Persisted as speakers.json. HUMAN-EDITABLE — editing it invalidates
    translation onward but leaves ASR and diarization checkpoints intact."""
    schema_version: str = SCHEMA_VERSION
    speakers: list[Speaker] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)

    def relationship(self, frm: str, to: str) -> Relationship:
        for r in self.relationships:
            if r.from_speaker == frm and r.to_speaker == to:
                return r
        # Safe neutral default rather than a crash: flagged by low confidence.
        return Relationship(from_speaker=frm, to_speaker=to,
                            self_pronoun="tôi", address_pronoun="anh",
                            tone_register="neutral", confidence=0.0,
                            rationale="default fallback — no inferred relationship")

    def fill_missing(self) -> list[tuple[str, str]]:
        """Add safe neutral defaults for any missing ordered pair. Returns the
        pairs that had to be defaulted, so the caller can warn."""
        ids = [s.id for s in self.speakers]
        have = {r.key for r in self.relationships}
        added: list[tuple[str, str]] = []
        for a in ids:
            for b in ids:
                if a != b and (a, b) not in have:
                    self.relationships.append(self.relationship(a, b))
                    added.append((a, b))
        return added


# ══════════════════════════════════════════════════════════ context ═════════

class GlossaryEntry(BaseModel):
    source: str
    target: str
    kind: Literal["person", "place", "product", "term", "org"] = "term"
    keep_latin: bool = True
    note: str | None = None


class SceneContext(BaseModel):
    schema_version: str = SCHEMA_VERSION
    synopsis: str = ""
    setting: str | None = None
    genre: str | None = None
    overall_register: Literal["formal", "neutral", "casual", "mixed"] = "neutral"
    domain: str | None = None
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    notes: str | None = None


# ════════════════════════════════════════════════════════════ words ═════════

class Word(BaseModel):
    text: str
    start: float | None = None      # None when forced alignment failed
    end: float | None = None
    score: float | None = None
    speaker: str | None = None


# ═════════════════════════════════════════════════════════ timing ══════════

class FitLever(str, Enum):
    NONE = "none"
    PACE = "tts_pace"
    BORROW = "borrow_silence"
    STRETCH = "time_stretch"
    REWRITE = "llm_rewrite"
    SPLIT = "segment_split"
    FAILED = "failed"


class TimingBudget(BaseModel):
    # Absolute anchors, copied from the source. NEVER recomputed.
    target_start: float
    target_end: float

    available_start: float = 0.0
    available_end: float = 0.0

    target_syllables: int = 0
    actual_syllables: int | None = None

    raw_tts_duration_s: float | None = None
    final_duration_s: float | None = None

    pace_applied: float = 1.0
    stretch_applied: float = 1.0
    rewrite_attempts: int = 0
    levers_used: list[FitLever] = Field(default_factory=list)

    overflow_s: float = 0.0
    fitted: bool = False

    @property
    def target_duration_s(self) -> float:
        return max(0.0, self.target_end - self.target_start)

    @property
    def available_duration_s(self) -> float:
        return max(0.0, self.available_end - self.available_start)

    @property
    def total_speed_factor(self) -> float:
        return self.pace_applied * self.stretch_applied

    def note(self, lever: FitLever) -> None:
        if lever not in self.levers_used:
            self.levers_used.append(lever)


# ═════════════════════════════════════════════════════════════ QC ══════════

class QCFlag(str, Enum):
    OVERLAP_SPEECH = "overlap_speech"
    LOW_DIARIZATION_CONF = "low_diarization_confidence"
    UNALIGNED_WORDS = "unaligned_words"
    EXCESSIVE_STRETCH = "excessive_stretch"
    SEGMENT_OVERFLOW = "segment_overflow"
    TTS_FAILED = "tts_failed"
    TRANSLATION_FALLBACK = "translation_fallback"
    NOT_TRANSLATED = "not_translated"
    EMPTY_TRANSLATION = "empty_translation"
    VERY_SHORT_SEGMENT = "very_short_segment"
    SPEAKER_UNKNOWN = "speaker_unknown"
    MEANING_DROPPED = "meaning_dropped"


# ═══════════════════════════════════════════════════════════ segment ════════

class Segment(BaseModel):
    id: int
    speaker: str = "SPEAKER_UNK"
    addressee: str | None = None
    speaker_confidence: float = Field(0.0, ge=0.0, le=1.0)

    start: float
    end: float

    text_en_raw: str = ""
    text_en_normalised: str | None = None
    words: list[Word] = Field(default_factory=list)
    asr_confidence: float | None = None

    # Three distinct passes kept separately, so a bad line can be attributed to
    # translation or to length-fitting rather than guessed at.
    vi_literal: str | None = None
    vi_adapted: str | None = None
    vi_final: str | None = None
    dropped_nuance: str | None = None

    emotion: str | None = None
    is_question: bool = False

    voice_id: str | None = None
    tts_path: str | None = None
    tts_duration_s: float | None = None
    tts_engine: str | None = None

    timing: TimingBudget | None = None
    qc_flags: list[QCFlag] = Field(default_factory=list)

    @field_validator("end")
    @classmethod
    def _end_after_start(cls, v: float, info):
        start = info.data.get("start")
        if start is not None and v < start:
            raise ValueError(f"segment end {v} precedes start {start}")
        return v

    @property
    def duration_s(self) -> float:
        return self.end - self.start

    @property
    def speakable_text(self) -> str | None:
        """The text TTS should actually speak. Never vi_literal directly."""
        return self.vi_final or self.vi_adapted or self.vi_literal

    def flag(self, f: QCFlag) -> None:
        if f not in self.qc_flags:
            self.qc_flags.append(f)


# ═══════════════════════════════════════════════════════ voice map ══════════

class VoiceAssignment(BaseModel):
    speaker_id: str
    voice_id: str
    engine: str
    gender: Gender = Gender.UNKNOWN
    base_pace: float = 1.0
    pitch_shift_semitones: float = 0.0
    match_score: float | None = None
    manually_overridden: bool = False


class VoiceMap(BaseModel):
    """Persisted as voice_map.json. HUMAN-EDITABLE."""
    schema_version: str = SCHEMA_VERSION
    engine: str = ""
    assignments: list[VoiceAssignment] = Field(default_factory=list)

    def for_speaker(self, speaker_id: str) -> VoiceAssignment | None:
        for a in self.assignments:
            if a.speaker_id == speaker_id:
                return a
        return None


# ═══════════════════════════════════════════════════════ provenance ═════════

class StageProvenance(BaseModel):
    stage_id: str
    tool: str
    version: str = "unknown"
    model: str | None = None
    compute_type: str | None = None
    device: str = "cpu"
    started_at: str = Field(default_factory=utcnow)
    duration_s: float = 0.0
    input_hash: str = ""
    config_hash: str = ""


# ══════════════════════════════════════════════════════════ the job ═════════

class DubbingJob(BaseModel):
    """Root document — single source of truth for one dubbing job."""
    schema_version: str = SCHEMA_VERSION
    job_id: str
    created_at: str = Field(default_factory=utcnow)

    source_language: str = "en"
    target_language: str = "vi"

    media: MediaInfo
    separation: SeparationDecision | None = None
    speaker_table: SpeakerTable | None = None
    context: SceneContext | None = None
    segments: list[Segment] = Field(default_factory=list)
    voice_map: VoiceMap | None = None
    provenance: list[StageProvenance] = Field(default_factory=list)

    # aggregate QC
    total_segments: int = 0
    fitted_segments: int = 0
    failed_segments: int = 0
    max_overflow_s: float = 0.0
    mean_stretch: float = 1.0
    cumulative_drift_s: float = 0.0

    @property
    def fit_rate(self) -> float:
        return self.fitted_segments / self.total_segments if self.total_segments else 0.0

    @property
    def speaker_ids(self) -> list[str]:
        return sorted({s.speaker for s in self.segments})

    @model_validator(mode="after")
    def _drift_is_an_invariant(self):
        # Absolute anchoring makes drift structurally impossible. A non-zero
        # value means a stage chained durations — a bug, not a measurement.
        if abs(self.cumulative_drift_s) > 1e-6:
            raise ValueError(
                f"cumulative_drift_s must be 0.0 (got {self.cumulative_drift_s}); "
                "a stage chained segment durations instead of anchoring to "
                "absolute source timestamps"
            )
        return self
