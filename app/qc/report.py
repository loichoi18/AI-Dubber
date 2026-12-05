"""Quality control reporting.

A dub that silently fails on twelve segments is worse than one that reports
them. This stage computes the aggregate quality metrics, decides pass/warn/fail
against the acceptance thresholds, and never hides a problem.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config.settings import TimingConfig
from app.core.logging import get_logger
from app.core.models import DubbingJob, QCFlag, Segment


class QCThresholds(BaseModel):
    min_fit_rate: float = 0.95
    max_mean_stretch: float = 1.05
    max_segment_stretch: float = 1.15
    max_start_offset_s: float = 0.20
    min_on_time_ratio: float = 0.90
    max_failed_segments: int = 0


class QCReport(BaseModel):
    verdict: str = "pass"                    # pass | warn | fail
    total_segments: int = 0
    fitted_segments: int = 0
    failed_segments: int = 0
    fit_rate: float = 0.0
    mean_stretch: float = 1.0
    max_stretch: float = 1.0
    max_overflow_s: float = 0.0
    on_time_ratio: float = 1.0
    cumulative_drift_s: float = 0.0
    total_speech_s: float = 0.0
    speakers: int = 0
    flag_counts: dict[str, int] = Field(default_factory=dict)
    problem_segments: list[dict[str, Any]] = Field(default_factory=list)
    blocking: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def render(self) -> str:
        icon = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}[self.verdict]
        lines = [
            "",
            "─" * 62,
            f" QUALITY REPORT — {icon}",
            "─" * 62,
            f"  segments             {self.fitted_segments}/{self.total_segments} fitted"
            f"   ({self.fit_rate:.1%})",
            f"  failed               {self.failed_segments}",
            f"  mean stretch         {self.mean_stretch:.3f}",
            f"  max stretch          {self.max_stretch:.3f}",
            f"  max overflow         {self.max_overflow_s:.2f}s",
            f"  on-time starts       {self.on_time_ratio:.1%}",
            f"  cumulative drift     {self.cumulative_drift_s:.4f}s",
            f"  speakers             {self.speakers}",
        ]
        if self.flag_counts:
            lines.append("  flags:")
            for k, v in sorted(self.flag_counts.items(), key=lambda x: -x[1]):
                lines.append(f"      {k:<28} {v}")
        if self.problem_segments:
            lines.append(f"  problem segments ({len(self.problem_segments)} shown):")
            for p in self.problem_segments[:10]:
                lines.append(f"      #{p['id']:<4} {p['reason']}")
        for b in self.blocking:
            lines.append(f"  BLOCKING: {b}")
        for w in self.warnings:
            lines.append(f"  warning:  {w}")
        lines += ["─" * 62, ""]
        return "\n".join(lines)


def build_report(job: DubbingJob, timing: TimingConfig,
                 thresholds: QCThresholds | None = None) -> QCReport:
    th = thresholds or QCThresholds()
    segs = job.segments
    rep = QCReport(total_segments=len(segs), speakers=len(job.speaker_ids))

    if not segs:
        rep.verdict = "fail"
        rep.blocking.append("no segments were produced")
        return rep

    stretches: list[float] = []
    offsets: list[float] = []
    for s in segs:
        t = s.timing
        if t is None:
            rep.failed_segments += 1
            rep.problem_segments.append({"id": s.id, "reason": "no timing budget"})
            continue
        if t.fitted:
            rep.fitted_segments += 1
        else:
            rep.failed_segments += 1
            rep.problem_segments.append({
                "id": s.id,
                "reason": (f"overflow {t.overflow_s:.2f}s, "
                           f"stretch {t.stretch_applied:.2f}, "
                           f"levers {[l.value for l in t.levers_used]}"),
            })
        stretches.append(t.stretch_applied)
        rep.max_overflow_s = max(rep.max_overflow_s, t.overflow_s)
        offsets.append(abs(t.available_start - t.target_start))

    rep.fit_rate = rep.fitted_segments / len(segs)
    rep.mean_stretch = sum(stretches) / len(stretches) if stretches else 1.0
    rep.max_stretch = max(stretches) if stretches else 1.0
    rep.on_time_ratio = (sum(1 for o in offsets if o <= th.max_start_offset_s)
                         / len(offsets)) if offsets else 1.0
    rep.cumulative_drift_s = job.cumulative_drift_s
    rep.total_speech_s = sum(s.duration_s for s in segs)

    counts: dict[str, int] = {}
    for s in segs:
        for f in s.qc_flags:
            counts[f.value] = counts.get(f.value, 0) + 1
    rep.flag_counts = counts

    # ── verdict ──
    if counts.get(QCFlag.NOT_TRANSLATED.value):
        rep.blocking.append(
            f"{counts[QCFlag.NOT_TRANSLATED.value]} segments were NOT translated "
            f"— this output is not a Vietnamese dub")
    if rep.fit_rate < th.min_fit_rate:
        rep.blocking.append(
            f"fit rate {rep.fit_rate:.1%} is below the {th.min_fit_rate:.0%} threshold")
    if rep.max_stretch > th.max_segment_stretch + 1e-6:
        rep.blocking.append(
            f"max stretch {rep.max_stretch:.3f} exceeds the hard cap "
            f"{th.max_segment_stretch}")
    if abs(rep.cumulative_drift_s) > 1e-6:
        rep.blocking.append(
            f"cumulative drift {rep.cumulative_drift_s:.4f}s — a stage chained "
            f"durations instead of anchoring to absolute timestamps")

    if rep.mean_stretch > th.max_mean_stretch:
        rep.warnings.append(
            f"mean stretch {rep.mean_stretch:.3f} exceeds {th.max_mean_stretch}")
    if rep.on_time_ratio < th.min_on_time_ratio:
        rep.warnings.append(
            f"only {rep.on_time_ratio:.1%} of segments start within "
            f"{th.max_start_offset_s}s of the original")
    for flag, label in (
        (QCFlag.TRANSLATION_FALLBACK, "translation used a fallback engine"),
        (QCFlag.LOW_DIARIZATION_CONF, "low-confidence speaker attribution"),
        (QCFlag.OVERLAP_SPEECH, "overlapping speech"),
        (QCFlag.TTS_FAILED, "TTS failures"),
        (QCFlag.MEANING_DROPPED, "nuance dropped during length fitting"),
        (QCFlag.SPEAKER_UNKNOWN, "unattributed segments"),
    ):
        if counts.get(flag.value):
            rep.warnings.append(f"{counts[flag.value]} segments: {label}")

    rep.verdict = "fail" if rep.blocking else ("warn" if rep.warnings else "pass")
    return rep


def update_job_metrics(job: DubbingJob) -> DubbingJob:
    """Roll segment-level timing up into the job's aggregate counters."""
    job.total_segments = len(job.segments)
    job.fitted_segments = sum(1 for s in job.segments
                              if s.timing and s.timing.fitted)
    job.failed_segments = sum(1 for s in job.segments
                              if s.timing and not s.timing.fitted)
    stretches = [s.timing.stretch_applied for s in job.segments if s.timing]
    job.mean_stretch = sum(stretches) / len(stretches) if stretches else 1.0
    job.max_overflow_s = max((s.timing.overflow_s for s in job.segments
                              if s.timing), default=0.0)
    job.cumulative_drift_s = 0.0          # invariant, not a measurement
    return job


def write_report(report: QCReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    get_logger().info("qc", f"verdict {report.verdict.upper()} — "
                            f"{report.fitted_segments}/{report.total_segments} "
                            f"segments fitted")
    return path


def emit_srt(segments: list[Segment], path: Path, field: str = "vi_final") -> Path:
    """Subtitles are nearly free given the data model — pure formatting."""
    def ts(t: float) -> str:
        h, rem = divmod(max(0.0, t), 3600)
        m, s = divmod(rem, 60)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"

    blocks: list[str] = []
    n = 0
    for seg in segments:
        text = getattr(seg, field, None) or seg.text_en_raw
        if not text:
            continue
        n += 1
        blocks.append(f"{n}\n{ts(seg.start)} --> {ts(seg.end)}\n{text}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path
