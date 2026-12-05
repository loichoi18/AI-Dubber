"""Speaker → Vietnamese voice assignment.

Generic voices, assigned using acoustic evidence from the original speaker —
not voice cloning. Cloning an English voice and generating Vietnamese carries
English phonetic habits into the output, so a Vietnamese listener hears a
foreigner speaking Vietnamese; zero-shot cloning also varies between calls, so
a character's voice drifts across a long video. A clean, consistent generic
voice beats an unstable cloned one.

The gender heuristic is exactly that — a heuristic. It misclassifies some
speakers, which is why voice_map.json is written out and can be hand-edited.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from app.audio.io import read
from app.config.settings import TTSConfig
from app.core.logging import get_logger
from app.core.models import (
    Gender, Segment, Speaker, SpeakerTable, VoiceAssignment, VoiceMap,
)
from app.diarization.engines import _estimate_f0
from app.tts.base import TTSEngine, Voice

# Conventional adult speaking-F0 bands. The gap between them is deliberately
# left ambiguous rather than forced into a guess.
MALE_MAX_F0 = 165.0
FEMALE_MIN_F0 = 185.0


def estimate_speaker_acoustics(segments: list[Segment], audio_path: Path,
                               max_samples: int = 12) -> dict[str, dict]:
    """Measure mean F0 and speaking rate per speaker from the source audio."""
    wav, sr = read(audio_path, mono=True)
    by_speaker: dict[str, list[Segment]] = {}
    for s in segments:
        by_speaker.setdefault(s.speaker, []).append(s)

    out: dict[str, dict] = {}
    for speaker, segs in by_speaker.items():
        segs_sorted = sorted(segs, key=lambda s: s.duration_s, reverse=True)
        f0s: list[float] = []
        for seg in segs_sorted[:max_samples]:
            a, b = int(seg.start * sr), int(seg.end * sr)
            chunk = wav[a:b]
            if len(chunk) < sr * 0.2:
                continue
            # Average several short windows — a single estimate is noisy.
            win = int(sr * 0.4)
            for i in range(0, max(1, len(chunk) - win), win):
                f0 = _estimate_f0(chunk[i:i + win], sr)
                if 50.0 < f0 < 400.0:
                    f0s.append(f0)
        total_words = sum(len(s.text_en_raw.split()) for s in segs)
        total_time = sum(s.duration_s for s in segs)
        out[speaker] = {
            "mean_f0": float(np.median(f0s)) if f0s else None,
            "f0_samples": len(f0s),
            "words_per_sec": (total_words / total_time) if total_time else 0.0,
            "total_speech_s": total_time,
            "segment_count": len(segs),
        }
    return out


def infer_gender(mean_f0: float | None) -> tuple[Gender, float]:
    """Map median F0 onto a gender guess with an honest confidence."""
    if mean_f0 is None:
        return Gender.UNKNOWN, 0.0
    if mean_f0 <= MALE_MAX_F0:
        conf = min(0.9, 0.5 + (MALE_MAX_F0 - mean_f0) / 100.0)
        return Gender.MALE, round(conf, 2)
    if mean_f0 >= FEMALE_MIN_F0:
        conf = min(0.9, 0.5 + (mean_f0 - FEMALE_MIN_F0) / 100.0)
        return Gender.FEMALE, round(conf, 2)
    # Between the bands: report the lean, but with low confidence.
    midpoint = (MALE_MAX_F0 + FEMALE_MIN_F0) / 2
    lean = Gender.FEMALE if mean_f0 > midpoint else Gender.MALE
    return lean, 0.35


def load_voice_pool(engine: TTSEngine, cfg: TTSConfig,
                    repo_root: Path) -> list[Voice]:
    """Voice pool from the engine itself, optionally filtered by the YAML file.

    Vendor catalogues change, so the live list wins; the YAML narrows and
    annotates it rather than replacing it.
    """
    log = get_logger()
    try:
        live = engine.list_voices()
    except Exception as e:
        log.warn("voices", f"could not enumerate voices from {engine.name}: {e}")
        live = []

    path = repo_root / cfg.voices_file
    configured: dict[str, dict] = {}
    if path.exists():
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for entry in (data.get("voices") or []):
                if isinstance(entry, dict) and entry.get("id"):
                    configured[str(entry["id"])] = entry
        except yaml.YAMLError as e:
            log.warn("voices", f"{path.name} is not valid YAML ({e}) — ignoring")

    if not live:
        pool = [Voice(id=k,
                      gender=Gender(v.get("gender", "unknown")),
                      pitch_band=v.get("pitch_band", "mid"),
                      region=v.get("region"), label=v.get("label"))
                for k, v in configured.items()]
        return pool

    if configured:
        filtered = [v for v in live if v.id in configured]
        if filtered:
            for v in filtered:
                meta = configured[v.id]
                v.pitch_band = meta.get("pitch_band", v.pitch_band)
                v.region = meta.get("region", v.region)
                if meta.get("gender") and v.gender == Gender.UNKNOWN:
                    v.gender = Gender(meta["gender"])
            return filtered
        log.warn("voices", f"none of the voices in {path.name} exist on "
                           f"{engine.name} — using the engine's full list")
    return live


def assign_voices(segments: list[Segment], table: SpeakerTable,
                  audio_path: Path, engine: TTSEngine, cfg: TTSConfig,
                  repo_root: Path) -> VoiceMap:
    """Assign a distinct Vietnamese voice to each diarized speaker."""
    log = get_logger()
    pool = load_voice_pool(engine, cfg, repo_root)
    if not pool:
        from app.core.errors import TTSError
        raise TTSError(
            f"no Vietnamese voices available from {engine.name}",
            stage="voices", component=engine.name,
            action=("Check credentials, or edit configs/voices_vi.yaml to list "
                    "valid voice ids for this engine."),
        )

    acoustics = estimate_speaker_acoustics(segments, audio_path)
    speakers = sorted({s.speaker for s in segments})

    # Update the speaker table with what the audio tells us.
    for spk in speakers:
        info = acoustics.get(spk, {})
        gender, conf = infer_gender(info.get("mean_f0"))
        existing = next((s for s in table.speakers if s.id == spk), None)
        if existing is None:
            existing = Speaker(id=spk)
            table.speakers.append(existing)
        existing.mean_f0_hz = info.get("mean_f0")
        existing.total_speech_s = info.get("total_speech_s", 0.0)
        existing.segment_count = info.get("segment_count", 0)
        # An LLM inference from dialogue content beats an F0 guess, so only
        # fill in what is still unknown.
        if existing.inferred_gender == Gender.UNKNOWN:
            existing.inferred_gender = gender
            existing.gender_confidence = conf

    # Order by speaking time so the most prominent speaker picks first.
    ranked = sorted(speakers,
                    key=lambda s: acoustics.get(s, {}).get("total_speech_s", 0.0),
                    reverse=True)

    assignments: list[VoiceAssignment] = []
    taken: set[str] = set()
    for spk in ranked:
        sp = next((s for s in table.speakers if s.id == spk), None)
        want_gender = sp.inferred_gender if sp else Gender.UNKNOWN
        f0 = (sp.mean_f0_hz if sp else None)
        voice, score = _pick(pool, want_gender, f0, taken)
        taken.add(voice.id)
        assignments.append(VoiceAssignment(
            speaker_id=spk, voice_id=voice.id, engine=engine.name,
            gender=voice.gender, match_score=score,
        ))
        log.info("voices", f"{spk} → {voice.id} "
                           f"({voice.gender.value}"
                           f"{f', f0≈{f0:.0f}Hz' if f0 else ''}"
                           f", match {score:.2f})")

    if len(pool) < len(speakers):
        log.warn("voices", f"{len(speakers)} speakers but only {len(pool)} "
                           f"voices — some voices are reused, which makes "
                           f"those speakers harder to tell apart")

    return VoiceMap(engine=engine.name,
                    assignments=sorted(assignments, key=lambda a: a.speaker_id))


def _pick(pool: list[Voice], gender: Gender, f0: float | None,
          taken: set[str]) -> tuple[Voice, float]:
    """Rank the pool by gender match then pitch similarity, preferring unused
    voices so speakers stay distinguishable."""
    def score(v: Voice) -> float:
        s = 0.0
        if gender != Gender.UNKNOWN and v.gender == gender:
            s += 0.6
        elif v.gender == Gender.UNKNOWN:
            s += 0.25
        if f0 is not None:
            band = _band_for_f0(f0, gender)
            if v.pitch_band == band:
                s += 0.3
            elif abs(_band_rank(v.pitch_band) - _band_rank(band)) == 1:
                s += 0.15
        else:
            s += 0.1
        if v.id not in taken:
            s += 0.5                 # distinctness dominates fine-grained match
        return s

    best = max(pool, key=score)
    raw = score(best)
    normalised = min(1.0, raw / 1.4) if best.id not in taken else min(1.0, raw / 0.9)
    return best, round(normalised, 2)


def _band_for_f0(f0: float, gender: Gender) -> str:
    if gender == Gender.MALE:
        return "low" if f0 < 110 else ("mid" if f0 < 140 else "high")
    if gender == Gender.FEMALE:
        return "low" if f0 < 195 else ("mid" if f0 < 230 else "high")
    return "low" if f0 < 150 else ("mid" if f0 < 200 else "high")


def _band_rank(band: str) -> int:
    return {"low": 0, "mid": 1, "high": 2}.get(band, 1)
