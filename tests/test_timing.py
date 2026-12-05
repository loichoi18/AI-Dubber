"""Timing — the most important test module.

Covers the syllable budget, the 7-lever fit cascade, and the anti-drift
invariant that makes cumulative desync structurally impossible.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.audio.io import read
from app.audio.mixing import assemble_dialogue
from app.config.settings import TimingConfig, TTSConfig
from app.core.models import FitLever, QCFlag, Segment, SpeakerTable, Speaker
from app.timing.budget import count_syllables, predicted_duration, target_syllables
from app.timing.fitter import DurationFitter, Neighbours, split_text
from app.tts.base import TTSEngine, TTSResult, Voice


# ── syllable counting ───────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("Chúng ta phải đi ngay", 5),
    ("Xin chào", 2),
    ("", 0),
    ("Mình phải đi ngay thôi anh.", 6),
])
def test_count_syllables_vietnamese(text: str, expected: int) -> None:
    assert count_syllables(text) == expected


def test_latin_names_count_by_their_own_syllables() -> None:
    """A foreign name takes longer to speak than one Vietnamese syllable, so
    counting it as 1 would under-budget the line."""
    assert count_syllables("Aurora") > 1


def test_budget_shrinks_with_pause_allowance() -> None:
    cfg = TimingConfig(vi_syllable_rate=6.0, pause_allowance=0.0)
    assert target_syllables(10.0, cfg) == 60
    cfg2 = TimingConfig(vi_syllable_rate=6.0, pause_allowance=0.2)
    assert target_syllables(10.0, cfg2) == 48


def test_budget_and_duration_are_inverses() -> None:
    cfg = TimingConfig(vi_syllable_rate=5.8, pause_allowance=0.0)
    n = target_syllables(4.0, cfg)
    assert predicted_duration(n, cfg) == pytest.approx(4.0, abs=0.2)


def test_budget_never_returns_zero() -> None:
    assert target_syllables(0.01, TimingConfig()) >= 1


# ── a controllable fake engine, for exercising the cascade ──────────────────

class ScriptedTTS(TTSEngine):
    """Generates real silent WAVs of an exactly controlled duration.

    Not a stand-in for a real voice — it exists so the fit cascade can be
    driven deterministically to each of its levers.
    """
    name = "scripted"
    native_sample_rate = 24000

    def __init__(self, seconds_per_syllable: float = 0.2,
                 supports_pace: bool = True) -> None:
        self.spa = seconds_per_syllable
        self.supports_pace = supports_pace
        self.calls: list[tuple[str, float]] = []

    def list_voices(self) -> list[Voice]:
        return [Voice(id="test-voice")]

    def generate(self, text: str, voice_id: str, output_path: Path, *,
                 pace: float = 1.0, pitch: float = 0.0) -> TTSResult:
        import soundfile as sf
        syllables = max(1, count_syllables(text))
        duration = syllables * self.spa / (pace if self.supports_pace else 1.0)
        self.calls.append((text, pace))
        n = int(duration * self.native_sample_rate)
        # Low-level noise rather than digital silence, so downstream measurement
        # and normalisation behave as they would with real speech.
        data = (np.random.default_rng(0).standard_normal(n) * 0.01).astype("float32")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), data, self.native_sample_rate)
        return TTSResult(path=output_path, duration_s=duration,
                         engine=self.name, voice_id=voice_id, pace=pace,
                         characters=len(text))


class ShorteningTranslator:
    """Stands in for the LLM rewrite lever."""
    name = "scripted"

    def __init__(self) -> None:
        self.requests = 0

    def shorten(self, segment, table, target):
        self.requests += 1
        words = (segment.vi_final or "").split()
        return " ".join(words[:max(1, target)]), "dropped trailing detail"


def _segment(id_: int, start: float, end: float, text: str) -> Segment:
    return Segment(id=id_, speaker="SPEAKER_00", addressee="SPEAKER_01",
                   start=start, end=end, text_en_raw="x", vi_final=text,
                   voice_id="test-voice")


def _table() -> SpeakerTable:
    t = SpeakerTable(speakers=[Speaker(id="SPEAKER_00"), Speaker(id="SPEAKER_01")])
    t.fill_missing()
    return t


# ── the cascade ─────────────────────────────────────────────────────────────

def test_segment_that_fits_uses_no_levers(tmp_path: Path) -> None:
    tts = ScriptedTTS(seconds_per_syllable=0.2)
    seg = _segment(1, 10.0, 14.0, "một hai ba bốn năm")       # 5 × 0.2 = 1.0s
    fitter = DurationFitter(tts, TimingConfig(), None, _table())
    fitter.fit(seg, Neighbours(None, 20.0), tmp_path)
    assert seg.timing.fitted
    assert seg.timing.pace_applied == 1.0
    assert seg.timing.stretch_applied == 1.0
    assert FitLever.STRETCH not in seg.timing.levers_used


def test_start_is_not_shifted_when_the_line_fits(tmp_path: Path) -> None:
    """Borrowing backwards is on-demand; a line that fits must not move."""
    tts = ScriptedTTS(seconds_per_syllable=0.1)
    seg = _segment(1, 10.0, 14.0, "một hai")
    fitter = DurationFitter(tts, TimingConfig(), None, _table())
    fitter.fit(seg, Neighbours(5.0, 20.0), tmp_path)
    assert seg.timing.available_start == pytest.approx(10.0)


def test_pace_lever_engages_for_a_modest_overrun(tmp_path: Path) -> None:
    tts = ScriptedTTS(seconds_per_syllable=0.2, supports_pace=True)
    # 12 syllables × 0.2 = 2.4s into a 2.0s slot, no room to borrow.
    seg = _segment(1, 10.0, 12.0, " ".join(["một"] * 12))
    cfg = TimingConfig(borrow_after_s=0.0, borrow_before_s=0.0)
    fitter = DurationFitter(tts, cfg, None, _table())
    fitter.fit(seg, Neighbours(10.0, 12.0), tmp_path)
    assert FitLever.PACE in seg.timing.levers_used
    assert 1.0 < seg.timing.pace_applied <= cfg.max_pace


def test_rewrite_lever_engages_for_a_large_overrun(tmp_path: Path) -> None:
    tts = ScriptedTTS(seconds_per_syllable=0.25, supports_pace=False)
    seg = _segment(1, 10.0, 12.0, " ".join(["một"] * 40))     # 10s into 2s
    translator = ShorteningTranslator()
    cfg = TimingConfig(borrow_after_s=0.0, borrow_before_s=0.0, max_rewrites=3)
    fitter = DurationFitter(tts, cfg, translator, _table())
    fitter.fit(seg, Neighbours(10.0, 12.0), tmp_path)
    assert translator.requests > 0
    assert FitLever.REWRITE in seg.timing.levers_used
    assert seg.dropped_nuance
    assert QCFlag.MEANING_DROPPED in seg.qc_flags


def test_hard_stretch_cap_is_never_exceeded(tmp_path: Path) -> None:
    """The cap is absolute: a segment that cannot fit is flagged, not crushed."""
    tts = ScriptedTTS(seconds_per_syllable=1.0, supports_pace=False)
    seg = _segment(1, 10.0, 11.0, " ".join(["một"] * 30))     # 30s into 1s
    cfg = TimingConfig(borrow_after_s=0.0, borrow_before_s=0.0, max_rewrites=0,
                       hard_stretch=1.15)
    fitter = DurationFitter(tts, cfg, None, _table())
    fitter.fit(seg, Neighbours(10.0, 11.0), tmp_path)
    assert seg.timing.stretch_applied <= cfg.hard_stretch + 1e-6
    assert not seg.timing.fitted
    assert QCFlag.SEGMENT_OVERFLOW in seg.qc_flags
    assert seg.timing.overflow_s > 0


def test_capped_stretch_that_closes_the_gap_counts_as_fitted(tmp_path: Path) -> None:
    """A segment rescued by the capped hard-stretch must report fitted=True.

    Regression: the failure path used to force fitted=False even when the
    stretch had actually brought the clip inside its budget, which understated
    the fit rate and sent users hunting a problem the cascade had solved.
    """
    # 1.12x over budget: too much for max_stretch (1.10), inside hard_stretch (1.15).
    tts = ScriptedTTS(seconds_per_syllable=0.2, supports_pace=False)
    seg = _segment(1, 10.0, 12.0, " ".join(["một"] * 11))      # 2.2s into 2.0s
    cfg = TimingConfig(borrow_after_s=0.0, borrow_before_s=0.0, max_rewrites=0,
                       max_stretch=1.05, hard_stretch=1.15, tolerance_s=0.05)
    fitter = DurationFitter(tts, cfg, None, _table())
    fitter.fit(seg, Neighbours(10.0, 12.0), tmp_path)

    assert seg.timing.stretch_applied <= cfg.hard_stretch + 1e-6
    assert seg.timing.fitted, "the capped stretch closed the gap — not a failure"
    assert seg.timing.overflow_s == 0.0
    assert QCFlag.SEGMENT_OVERFLOW not in seg.qc_flags
    # It is still worth flagging that the stretch exceeded the transparent limit.
    assert QCFlag.EXCESSIVE_STRETCH in seg.qc_flags


def test_borrowing_forward_uses_the_following_pause(tmp_path: Path) -> None:
    tts = ScriptedTTS(seconds_per_syllable=0.2)
    seg = _segment(1, 10.0, 11.0, " ".join(["một"] * 7))      # 1.4s into 1.0s
    cfg = TimingConfig(borrow_after_s=0.5)
    fitter = DurationFitter(tts, cfg, None, _table())
    fitter.fit(seg, Neighbours(9.0, 20.0), tmp_path)
    assert seg.timing.available_end > seg.end
    assert FitLever.BORROW in seg.timing.levers_used


def test_borrowing_never_collides_with_the_next_segment(tmp_path: Path) -> None:
    tts = ScriptedTTS(seconds_per_syllable=0.2)
    seg = _segment(1, 10.0, 11.0, " ".join(["một"] * 7))
    fitter = DurationFitter(tts, TimingConfig(), None, _table())
    fitter.fit(seg, Neighbours(9.0, 11.2), tmp_path)
    assert seg.timing.available_end <= 11.2


def test_very_short_segment_is_handled(tmp_path: Path) -> None:
    tts = ScriptedTTS(seconds_per_syllable=0.2)
    seg = _segment(1, 10.0, 10.15, "dạ")
    fitter = DurationFitter(tts, TimingConfig(), None, _table())
    fitter.fit(seg, Neighbours(None, 20.0), tmp_path)
    assert seg.timing is not None
    assert seg.tts_path


def test_empty_translation_is_flagged_not_crashed(tmp_path: Path) -> None:
    tts = ScriptedTTS()
    seg = _segment(1, 1.0, 2.0, "")
    seg.vi_final = None
    fitter = DurationFitter(tts, TimingConfig(), None, _table())
    fitter.fit(seg, Neighbours(None, None), tmp_path)
    assert QCFlag.EMPTY_TRANSLATION in seg.qc_flags


# ── the anti-drift invariant ────────────────────────────────────────────────

def test_absolute_anchoring_prevents_cumulative_drift(tmp_path: Path) -> None:
    """Every segment is placed at its own source timestamp.

    Even when each generated clip runs long, segment N+1 must still begin at
    its original moment — error is bounded per segment and cannot accumulate.
    """
    import soundfile as sf
    sr = 48000
    segments: list[Segment] = []
    for i in range(20):
        start = i * 3.0
        seg = _segment(i + 1, start, start + 2.0, "x")
        # Each clip is 20% longer than its slot.
        path = tmp_path / f"seg_{i+1:04d}.wav"
        sf.write(str(path), np.ones(int(2.4 * sr), dtype="float32") * 0.1, sr)
        seg.tts_path = str(path)
        from app.core.models import TimingBudget
        seg.timing = TimingBudget(target_start=start, target_end=start + 2.0,
                                  available_start=start,
                                  available_end=start + 2.4)
        segments.append(seg)

    out = tmp_path / "timeline.wav"
    _, drift = assemble_dialogue(segments, out, total_duration=70.0,
                                 sample_rate=sr, channels=2)
    assert drift == 0.0

    data, got_sr = read(out)
    assert got_sr == sr
    assert len(data) == int(70.0 * sr)

    # The last segment must still begin at 57.0s, not 57.0 + 19*0.4.
    last_start = int(57.0 * sr)
    window = np.abs(data[last_start:last_start + int(0.05 * sr)]).mean()
    assert window > 0.01, "final segment did not start at its absolute timestamp"


def test_assembly_length_matches_the_video_exactly(tmp_path: Path) -> None:
    out = tmp_path / "t.wav"
    assemble_dialogue([], out, total_duration=12.34, sample_rate=48000)
    data, sr = read(out)
    assert len(data) == int(round(12.34 * 48000))


def test_missing_tts_file_is_skipped_not_fatal(tmp_path: Path) -> None:
    seg = _segment(1, 1.0, 2.0, "x")
    seg.tts_path = str(tmp_path / "does_not_exist.wav")
    out = tmp_path / "t.wav"
    _, drift = assemble_dialogue([seg], out, total_duration=5.0)
    assert drift == 0.0
    assert out.exists()


# ── splitting ───────────────────────────────────────────────────────────────

def test_split_at_clause_boundary() -> None:
    result = split_text("Mình phải đi ngay, nhưng anh cần lấy áo khoác")
    assert result is not None
    left, right = result
    assert left and right
    assert "nhưng" in right or left.endswith("ngay")


def test_split_returns_none_without_a_boundary() -> None:
    assert split_text("Chúng ta đi thôi") is None
