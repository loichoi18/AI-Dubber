"""End-to-end integration: video in → dubbed video out, plus resume semantics.

These run fully offline: transcript-file ASR, spectral diarization, reference
Vietnamese, espeak synthesis. No API keys, no model downloads, no network.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app.config.settings import AppConfig, Secrets
from app.core.checkpoint import CheckpointManager
from app.media.probe import probe
from app.pipeline.runner import Pipeline, RunOptions


def _cfg(tmp_path: Path, **over) -> AppConfig:
    base = {
        "asr": {"engine": "transcript_file"},
        "alignment": {"enabled": False},
        "diarization": {"engine": "spectral", "fallback": "spectral"},
        "translation": {"provider": "passthrough", "context_prepass": False},
        "tts": {"provider": "espeak", "fallback": "none"},
        "vad": {"engine": "webrtc", "fallback": "energy"},
        "separation": {"mode": "skip"},
        "runtime": {"work_dir": str(tmp_path / "work")},
    }
    for k, v in over.items():
        base.setdefault(k, {}).update(v)
    return AppConfig.load(None, base)


def _run(video: Path, out: Path, cfg: AppConfig, transcript: Path,
         vi: Path, **kw):
    opts = RunOptions(input_path=video, output_path=out,
                      transcript=str(transcript),
                      reference_translation=str(vi), **kw)
    pipeline = Pipeline(cfg, Secrets(), opts)
    return pipeline, *pipeline.run()


def _probe_json(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def _video_md5(path: Path) -> str:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v",
         "-c", "copy", "-f", "md5", "-"],
        capture_output=True, text=True, check=True).stdout
    return out.strip()


# ── the acceptance test ─────────────────────────────────────────────────────

@pytest.mark.slow
def test_full_dub_produces_a_playable_video(tmp_path, speech_video,
                                            transcript_srt, vietnamese_srt):
    out = tmp_path / "dubbed.mp4"
    pipeline, job, report, produced = _run(
        speech_video, out, _cfg(tmp_path), transcript_srt, vietnamese_srt)

    assert produced == out and out.exists() and out.stat().st_size > 1000

    data = _probe_json(out)
    kinds = {s["codec_type"] for s in data["streams"]}
    assert kinds == {"video", "audio"}

    src = probe(speech_video)
    vid = next(s for s in data["streams"] if s["codec_type"] == "video")
    assert vid["codec_name"] == src.primary_video.codec
    assert int(vid["width"]) == src.primary_video.resolution.width
    assert int(vid["height"]) == src.primary_video.resolution.height

    # Duration is preserved to within a frame or so.
    assert float(data["format"]["duration"]) == pytest.approx(
        src.duration_s, abs=0.3)

    assert job.total_segments == 8
    assert len(job.speaker_ids) == 2
    assert report.cumulative_drift_s == 0.0
    assert report.fit_rate >= 0.95


@pytest.mark.slow
def test_video_bitstream_is_copied_not_reencoded(tmp_path, speech_video,
                                                 transcript_srt, vietnamese_srt):
    """The strongest possible check: the video stream hashes identically."""
    out = tmp_path / "copy.mp4"
    _run(speech_video, out, _cfg(tmp_path), transcript_srt, vietnamese_srt)
    assert _video_md5(out) == _video_md5(speech_video)


@pytest.mark.slow
def test_mkv_input_produces_mp4_output(tmp_path, fixtures, transcript_srt,
                                       vietnamese_srt):
    """The output format must not depend on the input being MP4."""
    src = fixtures / "two_speakers_music.mkv"
    out = tmp_path / "from_mkv.mp4"
    _run(src, out, _cfg(tmp_path), transcript_srt, vietnamese_srt)
    assert out.exists()
    assert "mp4" in _probe_json(out)["format"]["format_name"]


@pytest.mark.slow
def test_each_speaker_gets_a_distinct_voice(tmp_path, speech_video,
                                            transcript_srt, vietnamese_srt):
    out = tmp_path / "voices.mp4"
    _, job, _, _ = _run(speech_video, out, _cfg(tmp_path),
                        transcript_srt, vietnamese_srt)
    voices = {a.voice_id for a in job.voice_map.assignments}
    assert len(voices) == len(job.voice_map.assignments) == 2


@pytest.mark.slow
def test_final_audio_hits_the_loudness_target(tmp_path, speech_video,
                                              transcript_srt, vietnamese_srt):
    out = tmp_path / "loud.mp4"
    pipeline, *_ = _run(speech_video, out, _cfg(tmp_path),
                        transcript_srt, vietnamese_srt)
    final = pipeline.ck.path("15_final_audio.wav")
    assert final.exists()

    import soundfile as sf
    import pyloudnorm as pyln
    data, sr = sf.read(str(final))
    loudness = pyln.Meter(sr).integrated_loudness(data)
    assert loudness == pytest.approx(-16.0, abs=1.5), \
        f"integrated loudness {loudness:.1f} LUFS is off target"

    import numpy as np
    assert float(np.max(np.abs(data))) <= 1.0, "output must not clip"


@pytest.mark.slow
def test_all_artifacts_are_written(tmp_path, speech_video, transcript_srt,
                                   vietnamese_srt):
    out = tmp_path / "a.mp4"
    pipeline, *_ = _run(speech_video, out, _cfg(tmp_path),
                        transcript_srt, vietnamese_srt)
    root = pipeline.ck.root
    for name in ["01_media.json", "04_vad.json", "05_asr.json",
                 "07_diarization.json", "08_transcript.json",
                 "09_speakers.json", "10_translation.json",
                 "11_voice_map.json", "13_timing.json", "14_qc_report.json",
                 "15_final_audio.wav", "job.json"]:
        assert (root / name).exists(), f"missing artifact {name}"
    assert list((root / "12_tts").glob("seg_*.wav")), "no TTS segments written"


@pytest.mark.slow
def test_subtitles_are_emitted_on_request(tmp_path, speech_video,
                                          transcript_srt, vietnamese_srt):
    cfg = _cfg(tmp_path, runtime={"emit_subtitles": True})
    out = tmp_path / "subs.mp4"
    _run(speech_video, out, cfg, transcript_srt, vietnamese_srt)
    vi = out.with_suffix(".vi.srt")
    en = out.with_suffix(".en.srt")
    assert vi.exists() and en.exists()
    assert "Chúng ta" in vi.read_text(encoding="utf-8")


# ── resume semantics ────────────────────────────────────────────────────────

@pytest.mark.slow
def test_second_run_reuses_checkpoints(tmp_path, speech_video, transcript_srt,
                                       vietnamese_srt):
    """A rerun must not redo ASR or diarization."""
    cfg = _cfg(tmp_path)
    out = tmp_path / "r1.mp4"
    p1, *_ = _run(speech_video, out, cfg, transcript_srt, vietnamese_srt)
    job_id = p1.job_id
    first = {k: v.completed_at for k, v in p1.ck.stages.items()}

    p2, *_ = _run(speech_video, tmp_path / "r2.mp4", cfg, transcript_srt,
                  vietnamese_srt, job_id=job_id)
    for stage in ("S1", "S6", "S7", "S9"):
        assert p2.ck.stages[stage].completed_at == first[stage], \
            f"{stage} was re-run despite a valid checkpoint"


@pytest.mark.slow
def test_editing_speakers_json_invalidates_translation_only(
        tmp_path, speech_video, transcript_srt, vietnamese_srt):
    """The core workflow: fix a pronoun, rerun in seconds, not hours."""
    cfg = _cfg(tmp_path)
    p1, *_ = _run(speech_video, tmp_path / "s1.mp4", cfg,
                  transcript_srt, vietnamese_srt)
    asr_before = p1.ck.stages["S7"].completed_at
    diar_before = p1.ck.stages["S9"].completed_at

    # Hand-edit the speaker table, as a user would.
    from app.core.models import SpeakerTable
    table = p1.ck.load_model("09_speakers.json", SpeakerTable)
    table.relationships[0].self_pronoun = "em"
    table.relationships[0].address_pronoun = "anh"
    table.relationships[0].manually_overridden = True
    p1.ck.save_model("09_speakers.json", table)

    p2, *_ = _run(speech_video, tmp_path / "s2.mp4", cfg, transcript_srt,
                  vietnamese_srt, job_id=p1.job_id)
    assert p2.ck.stages["S7"].completed_at == asr_before, "ASR must not re-run"
    assert p2.ck.stages["S9"].completed_at == diar_before, \
        "diarization must not re-run"
    edited = p2.ck.load_model("09_speakers.json", SpeakerTable)
    assert edited.relationships[0].self_pronoun == "em", "the edit was lost"


@pytest.mark.slow
def test_force_stage_reruns_that_stage(tmp_path, speech_video, transcript_srt,
                                       vietnamese_srt):
    cfg = _cfg(tmp_path)
    p1, *_ = _run(speech_video, tmp_path / "f1.mp4", cfg,
                  transcript_srt, vietnamese_srt)
    before = p1.ck.stages["S9"].completed_at
    p2, *_ = _run(speech_video, tmp_path / "f2.mp4", cfg, transcript_srt,
                  vietnamese_srt, job_id=p1.job_id, force_stages=("S9",))
    assert p2.ck.stages["S9"].completed_at != before


@pytest.mark.slow
def test_deleting_one_tts_segment_regenerates_only_that_one(
        tmp_path, speech_video, transcript_srt, vietnamese_srt):
    """A single TTS failure must not resynthesise the whole video."""
    cfg = _cfg(tmp_path)
    p1, *_ = _run(speech_video, tmp_path / "t1.mp4", cfg,
                  transcript_srt, vietnamese_srt)
    tts_dir = p1.ck.root / "12_tts"
    files = sorted(tts_dir.glob("seg_*.wav"))
    assert len(files) == 8
    victim = files[3]
    others = {f.name: f.stat().st_mtime_ns for f in files if f != victim}
    victim.unlink()

    p2, *_ = _run(speech_video, tmp_path / "t2.mp4", cfg, transcript_srt,
                  vietnamese_srt, job_id=p1.job_id)
    assert victim.exists(), "the deleted segment was not regenerated"
    for name, mtime in others.items():
        assert (tts_dir / name).stat().st_mtime_ns == mtime, \
            f"{name} was needlessly regenerated"


# ── audio-only and edge cases ───────────────────────────────────────────────

@pytest.mark.slow
def test_dry_run_does_no_work(tmp_path, speech_video):
    cfg = _cfg(tmp_path)
    opts = RunOptions(input_path=speech_video,
                      output_path=tmp_path / "never.mp4", dry_run=True)
    pipeline = Pipeline(cfg, Secrets(), opts)
    job, report, produced = pipeline.run()
    assert produced is None
    assert not (tmp_path / "never.mp4").exists()


def test_estimate_scales_with_duration(config):
    from app.pipeline.estimate import estimate
    from app.core.models import MediaInfo
    short = estimate(MediaInfo(path="a", container="mp4", duration_s=300.0), config)
    long = estimate(MediaInfo(path="a", container="mp4", duration_s=3600.0), config)
    assert long.vi_characters > short.vi_characters
    assert long.runtime_s > short.runtime_s


def test_google_free_tier_is_reflected_in_the_estimate(config):
    from app.pipeline.estimate import estimate
    from app.core.models import MediaInfo
    config.tts.provider = "google"
    est = estimate(MediaInfo(path="a", container="mp4", duration_s=3600.0), config)
    assert est.tts_cost_after_free_tier_usd == 0.0, \
        "an hour of video sits well inside the 1M free characters"
