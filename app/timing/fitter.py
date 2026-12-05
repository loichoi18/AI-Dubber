"""Duration alignment — the 7-lever fit cascade.

Levers are ordered by quality cost, cheapest first:

  L1  length-aware translation   zero cost — it is just a different sentence
  L2  borrow adjacent silence    zero cost — that space was empty anyway
  L3  TTS pace control           very low — the engine resynthesises naturally
  L4  post-hoc time stretch      low, and rising with the ratio (cap 10%/15%)
  L5  LLM shorten + resynthesise zero to low — may lose nuance, which is logged
  L6  segment split              low — changes phrasing rhythm
  L7  accept overflow + FLAG     high — never silent

Fixing length in the text is free; fixing it in the audio always costs quality.
That is why the audio levers come last.

The anti-drift invariant: each segment is placed at its OWN absolute source
timestamp. Durations are never chained, so error is bounded per segment and
cannot accumulate across a long video.
"""
from __future__ import annotations

from pathlib import Path

from app.audio.timestretch import time_stretch
from app.config.settings import TimingConfig
from app.core.logging import get_logger
from app.core.models import FitLever, QCFlag, Segment, SpeakerTable, TimingBudget
from app.timing.budget import count_syllables, target_syllables
from app.tts.base import TTSEngine


class Neighbours:
    """How much empty space surrounds a segment."""

    __slots__ = ("prev_end", "next_start")

    def __init__(self, prev_end: float | None, next_start: float | None) -> None:
        self.prev_end = prev_end
        self.next_start = next_start


def compute_neighbours(segments: list[Segment], index: int,
                       total_duration: float) -> Neighbours:
    prev_end = segments[index - 1].end if index > 0 else None
    next_start = segments[index + 1].start if index + 1 < len(segments) else None
    return Neighbours(prev_end, next_start)


class DurationFitter:
    def __init__(self, tts: TTSEngine, cfg: TimingConfig,
                 translator=None, table: SpeakerTable | None = None) -> None:
        self.tts = tts
        self.cfg = cfg
        self.translator = translator
        self.table = table

    # ── L2: free space ──
    def _budget(self, seg: Segment, nb: Neighbours) -> TimingBudget:
        """Initial budget.

        The start is NOT moved earlier here. Shifting a line that already fits
        would desync it from the picture for no reason, so borrowing backwards
        is an on-demand lever (see `_borrow_backwards`), not a default.

        Extending forwards into the following pause is free and does not move
        the moment speech begins, so it is taken up front.
        """
        b = TimingBudget(target_start=seg.start, target_end=seg.end)
        b.available_start = seg.start

        end = seg.end + self.cfg.borrow_after_s
        if nb.next_start is not None:
            end = min(end, nb.next_start - 0.05)
        b.available_end = max(seg.end, end)

        if b.available_end > seg.end + 1e-3:
            b.note(FitLever.BORROW)

        b.target_syllables = target_syllables(b.available_duration_s, self.cfg)
        b.actual_syllables = count_syllables(seg.speakable_text or "")
        return b

    def _borrow_backwards(self, budget: TimingBudget, nb: Neighbours,
                          needed_s: float) -> bool:
        """Move the start earlier, but only as far as the overrun requires.

        Returns True if any space was gained. Each segment starts as close to
        its original moment as it can, so a line that fits is never shifted.
        """
        floor = 0.0 if nb.prev_end is None else nb.prev_end + 0.05
        room = budget.available_start - max(0.0, floor)
        take = min(room, self.cfg.borrow_before_s, max(0.0, needed_s))
        if take <= 1e-3:
            return False
        budget.available_start -= take
        budget.note(FitLever.BORROW)
        return True

    # ── the cascade ──
    def fit(self, seg: Segment, nb: Neighbours, out_dir: Path,
            metrics=None) -> Segment:
        log = get_logger()
        text = seg.speakable_text
        if not text or not text.strip():
            seg.flag(QCFlag.EMPTY_TRANSLATION)
            seg.timing = self._budget(seg, nb)
            return seg

        budget = self._budget(seg, nb)
        seg.timing = budget
        out_path = out_dir / f"seg_{seg.id:04d}.wav"
        voice = seg.voice_id or ""
        avail = budget.available_duration_s
        tolerance = self.cfg.tolerance_s

        for attempt in range(self.cfg.max_rewrites + 1):
            # ── synthesise at natural pace ──
            result = self.tts.generate(seg.vi_final or text, voice, out_path,
                                       pace=1.0)
            budget.raw_tts_duration_s = result.duration_s
            budget.actual_syllables = count_syllables(seg.vi_final or text)

            if result.duration_s <= avail + tolerance:
                return self._commit(seg, budget, result.duration_s, out_path)

            # ── L2b: borrow backwards, but only as much as the overrun needs ──
            if self._borrow_backwards(budget, nb,
                                      result.duration_s - avail + tolerance):
                avail = budget.available_duration_s
                if result.duration_s <= avail + tolerance:
                    return self._commit(seg, budget, result.duration_s, out_path)

            ratio = result.duration_s / max(avail, 1e-3)

            # ── L3: TTS pace control (preferred over stretching) ──
            # Apply it as far as it goes even when it cannot close the whole
            # gap: pace is cheaper than stretching, so spending it first and
            # escalating for the remainder always beats skipping it.
            if self.tts.supports_pace and ratio > 1.0:
                pace = min(ratio, self.cfg.max_pace)
                result = self.tts.generate(seg.vi_final or text, voice,
                                           out_path, pace=pace)
                budget.pace_applied = pace
                budget.note(FitLever.PACE)
                if result.duration_s <= avail + tolerance:
                    return self._commit(seg, budget, result.duration_s, out_path)
                ratio = result.duration_s / max(avail, 1e-3)

            # ── L4: bounded post-hoc time stretch ──
            if ratio <= self.cfg.max_stretch:
                stretched = out_path.with_name(out_path.stem + "_fit.wav")
                time_stretch(out_path, stretched, ratio,
                             engine=self.cfg.stretch_engine)
                stretched.replace(out_path)
                budget.stretch_applied = ratio
                budget.note(FitLever.STRETCH)
                from app.media.ffmpeg import audio_duration
                return self._commit(seg, budget, audio_duration(out_path),
                                    out_path)

            # ── L5: ask for a shorter line, then loop ──
            if attempt < self.cfg.max_rewrites and self.translator and self.table:
                shrink = 1.0 / ratio
                new_target = max(3, int(budget.target_syllables * shrink * 0.92))
                rewritten = self.translator.shorten(seg, self.table, new_target)
                if rewritten:
                    seg.vi_final, dropped = rewritten
                    if dropped:
                        seg.dropped_nuance = dropped
                        seg.flag(QCFlag.MEANING_DROPPED)
                    budget.rewrite_attempts += 1
                    budget.note(FitLever.REWRITE)
                    if metrics is not None:
                        metrics.retries += 1
                    log.debug("timing", f"segment {seg.id}: rewritten to "
                                        f"{new_target} syllables (attempt "
                                        f"{attempt + 1})")
                    continue
            break

        # ── L7: give up, but loudly ──
        final_ratio = min(budget.raw_tts_duration_s / max(avail, 1e-3),
                          self.cfg.hard_stretch)
        if final_ratio > 1.0:
            stretched = out_path.with_name(out_path.stem + "_fit.wav")
            time_stretch(out_path, stretched, final_ratio,
                         engine=self.cfg.stretch_engine)
            stretched.replace(out_path)
            budget.stretch_applied = final_ratio
            budget.note(FitLever.STRETCH)

        from app.media.ffmpeg import audio_duration
        actual = audio_duration(out_path)

        # Let _commit judge from the ACTUAL duration. The capped stretch often
        # does close the gap, and reporting such a segment as failed would
        # understate the fit rate and send the user hunting a problem that the
        # cascade already solved.
        seg = self._commit(seg, budget, actual, out_path)

        if budget.stretch_applied > self.cfg.max_stretch + 1e-6:
            seg.flag(QCFlag.EXCESSIVE_STRETCH)
        if not budget.fitted:
            budget.note(FitLever.FAILED)
            seg.flag(QCFlag.SEGMENT_OVERFLOW)
            log.warn("timing", f"segment {seg.id} overruns by "
                               f"{budget.overflow_s:.2f}s "
                               f"(stretch {budget.stretch_applied:.2f}, "
                               f"levers: {[l.value for l in budget.levers_used]})")
        return seg

    def _commit(self, seg: Segment, budget: TimingBudget, duration: float,
                path: Path, fitted: bool = True) -> Segment:
        budget.final_duration_s = duration
        budget.fitted = fitted and duration <= budget.available_duration_s + \
            self.cfg.tolerance_s
        if not budget.levers_used:
            budget.note(FitLever.NONE)
        if budget.fitted:
            budget.overflow_s = 0.0
        else:
            budget.overflow_s = max(0.0, duration - budget.available_duration_s)
        seg.timing = budget
        seg.tts_path = str(path)
        seg.tts_duration_s = duration
        seg.tts_engine = self.tts.name
        return seg


def can_split(seg: Segment, min_duration: float = 4.0) -> bool:
    """A segment is splittable if it is long enough and has a clause boundary."""
    if seg.duration_s < min_duration:
        return False
    text = seg.vi_final or seg.vi_adapted or ""
    return any(m in text for m in (",", ";", " và ", " nhưng ", " thì ", " rồi "))


def split_text(text: str) -> tuple[str, str] | None:
    """Split Vietnamese text at the clause boundary nearest the midpoint.

    Never split mid-clause: a sentence broken after a classifier or before a
    sentence-final particle sounds broken rather than merely fast.
    """
    # Punctuation ends a clause, so cut AFTER it. A conjunction begins the next
    # clause, so cut BEFORE it — splitting after "nhưng" would strand the
    # conjunction at the end of the first half, which sounds broken.
    markers = [(",", "after"), (";", "after"), (" và ", "before"),
               (" nhưng ", "before"), (" thì ", "before"), (" rồi ", "before")]
    mid = len(text) / 2
    best: tuple[int, int] | None = None
    for m, side in markers:
        idx = 0
        while (idx := text.find(m, idx)) != -1:
            cut = idx + len(m) if side == "after" else idx + 1
            dist = abs(cut - mid)
            if best is None or dist < best[1]:
                best = (cut, int(dist))
            idx += len(m)
    if best is None:
        return None
    cut = best[0]
    left, right = text[:cut].strip(" ,;"), text[cut:].strip(" ,;")
    if not left or not right:
        return None
    return left, right
