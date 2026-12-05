"""Schemas, checkpointing, config, logging redaction."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import AppConfig, Secrets
from app.core.checkpoint import CheckpointManager, StageStatus
from app.core.errors import CheckpointError, ConfigError, DubbingError
from app.core.logging import redact
from app.core.models import (DubbingJob, MediaInfo, Relationship, Resolution,
                             Segment, Speaker, SpeakerTable, TimingBudget,
                             VideoStream)


def _media() -> MediaInfo:
    return MediaInfo(path="x.mp4", container="mp4", duration_s=10.0,
                     video_streams=[VideoStream(
                         index=0, codec="h264",
                         resolution=Resolution(width=1920, height=1080),
                         fps=29.97)])


# ── schemas ─────────────────────────────────────────────────────────────────

def test_relationships_are_directional_and_asymmetric() -> None:
    """A junior says em/anh; the senior says tôi/em back. Both must exist."""
    t = SpeakerTable(speakers=[Speaker(id="SPEAKER_00"), Speaker(id="SPEAKER_01")])
    added = t.fill_missing()
    assert set(added) == {("SPEAKER_00", "SPEAKER_01"),
                          ("SPEAKER_01", "SPEAKER_00")}


def test_relationship_lookup_falls_back_safely() -> None:
    t = SpeakerTable(speakers=[Speaker(id="A"), Speaker(id="B")])
    r = t.relationship("A", "B")
    assert r.self_pronoun == "tôi" and r.address_pronoun == "anh"
    assert r.confidence == 0.0, "an uninferred relationship must look uncertain"


def test_explicit_relationship_wins_over_default() -> None:
    t = SpeakerTable(
        speakers=[Speaker(id="A"), Speaker(id="B")],
        relationships=[Relationship(from_speaker="A", to_speaker="B",
                                    self_pronoun="em", address_pronoun="anh",
                                    tone_register="polite_deferential",
                                    confidence=0.8)])
    assert t.relationship("A", "B").self_pronoun == "em"
    assert t.relationship("B", "A").self_pronoun == "tôi"   # not inferred


def test_drift_is_an_enforced_invariant() -> None:
    """Non-zero drift means a stage chained durations — a bug, not a metric."""
    with pytest.raises(Exception):
        DubbingJob(job_id="j", media=_media(), cumulative_drift_s=0.4)


def test_segment_end_must_follow_start() -> None:
    with pytest.raises(Exception):
        Segment(id=1, start=5.0, end=2.0)


def test_speakable_text_never_returns_the_literal_when_final_exists() -> None:
    s = Segment(id=1, start=0, end=1, vi_literal="A", vi_adapted="B",
                vi_final="C")
    assert s.speakable_text == "C"
    s.vi_final = None
    assert s.speakable_text == "B"


def test_timing_budget_derives_durations() -> None:
    b = TimingBudget(target_start=1.0, target_end=3.0,
                     available_start=0.9, available_end=3.6,
                     pace_applied=1.05, stretch_applied=1.02)
    assert b.target_duration_s == pytest.approx(2.0)
    assert b.available_duration_s == pytest.approx(2.7)
    assert b.total_speed_factor == pytest.approx(1.071, abs=1e-3)


def test_media_summary_shape() -> None:
    s = _media().summary()
    assert s["resolution"] == [1920, 1080]
    assert s["fps"] == pytest.approx(29.97, abs=0.01)


# ── checkpointing ───────────────────────────────────────────────────────────

def test_stage_reruns_only_when_inputs_or_config_change(tmp_path: Path) -> None:
    ck = CheckpointManager(tmp_path, "job1")
    assert ck.should_run("S1", "h1", "c1")
    ck.save_model("a.json", _media())
    ck.record("S1", input_hash="h1", config_hash="c1", artifact="a.json",
              duration_s=1.0)
    assert not ck.should_run("S1", "h1", "c1")
    assert ck.should_run("S1", "h2", "c1"), "input change must invalidate"
    assert ck.should_run("S1", "h1", "c2"), "config change must invalidate"


def test_force_overrides_a_valid_checkpoint(tmp_path: Path) -> None:
    ck = CheckpointManager(tmp_path, "job1")
    ck.save_model("a.json", _media())
    ck.record("S1", input_hash="h", config_hash="c", artifact="a.json",
              duration_s=0.1)
    assert not ck.should_run("S1", "h", "c")
    ck.force("S1")
    assert ck.should_run("S1", "h", "c")


def test_deleted_artifact_invalidates_the_stage(tmp_path: Path) -> None:
    ck = CheckpointManager(tmp_path, "job1")
    ck.save_model("a.json", _media())
    ck.record("S1", input_hash="h", config_hash="c", artifact="a.json",
              duration_s=0.1)
    (ck.root / "a.json").unlink()
    assert ck.should_run("S1", "h", "c")


def test_state_survives_a_new_manager(tmp_path: Path) -> None:
    ck = CheckpointManager(tmp_path, "job1")
    ck.save_model("a.json", _media())
    ck.record("S1", input_hash="h", config_hash="c", artifact="a.json",
              duration_s=2.5)
    reopened = CheckpointManager(tmp_path, "job1")
    assert reopened.stages["S1"].status == StageStatus.COMPLETED
    assert reopened.stages["S1"].duration_s == 2.5


def test_roundtrip_is_lossless(tmp_path: Path) -> None:
    ck = CheckpointManager(tmp_path, "job1")
    original = _media()
    ck.save_model("m.json", original)
    assert ck.load_model("m.json", MediaInfo) == original


def test_missing_checkpoint_gives_an_actionable_error(tmp_path: Path) -> None:
    ck = CheckpointManager(tmp_path, "job1")
    with pytest.raises(CheckpointError) as ei:
        ck.load_model("nope.json", MediaInfo)
    assert ei.value.action


def test_schema_mismatch_is_reported_clearly(tmp_path: Path) -> None:
    ck = CheckpointManager(tmp_path, "job1")
    (ck.root / "bad.json").write_text('{"totally": "wrong"}')
    with pytest.raises(CheckpointError) as ei:
        ck.load_model("bad.json", MediaInfo)
    assert "schema" in ei.value.cause.lower()


# ── config & secrets ────────────────────────────────────────────────────────

def test_defaults_match_the_phase1_decisions() -> None:
    c = AppConfig()
    assert c.media.allow_video_reencode is False, "must default to -c:v copy"
    assert c.asr.compute_type == "int8_float16", "must fit a 6 GB card"
    assert c.asr.condition_on_previous_text is False, "hallucination guard"
    assert c.timing.hard_stretch == 1.15
    assert c.mixing.target_lufs == -16.0
    assert c.translation.window_stride < c.translation.window_size, \
        "windows must overlap for pronoun continuity"


def test_yaml_file_is_loaded(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("timing:\n  hard_stretch: 1.25\nmixing:\n  target_lufs: -23\n")
    cfg = AppConfig.load(p)
    assert cfg.timing.hard_stretch == 1.25
    assert cfg.mixing.target_lufs == -23.0
    assert cfg.asr.model == "large-v3", "unspecified values keep their defaults"


def test_overrides_win_over_the_file(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("asr:\n  model: large-v3\n")
    cfg = AppConfig.load(p, {"asr": {"model": "large-v3-turbo"}})
    assert cfg.asr.model == "large-v3-turbo"


def test_bad_yaml_is_reported(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("asr:\n  model: [unclosed\n")
    with pytest.raises(ConfigError):
        AppConfig.load(p)


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        AppConfig.load(tmp_path / "absent.yaml")


def test_secrets_are_never_exposed_in_repr(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSuperSecretValue123")
    s = Secrets()
    assert "SuperSecret" not in repr(s)
    assert s.redacted()["gemini"] == "***set***"
    assert s.get("gemini") == "AIzaSuperSecretValue123"


def test_missing_credential_names_the_variable() -> None:
    s = Secrets()
    import os
    os.environ.pop("ELEVENLABS_API_KEY", None)
    s._values["elevenlabs"] = None
    with pytest.raises(ConfigError) as ei:
        s.require("elevenlabs", stage="tts", component="elevenlabs")
    assert "ELEVENLABS_API_KEY" in ei.value.action


# ── logging redaction ───────────────────────────────────────────────────────

@pytest.mark.parametrize("secret", [
    "sk-abcdefghijklmnop1234",
    "hf_ABCDEFGHIJKLMNOP",
    "AIzaSyABCDEFGHIJKLMNOP",
])
def test_secrets_are_redacted_from_logs(secret: str) -> None:
    assert secret not in redact(f"calling api with key={secret} now")


def test_usernames_are_redacted_from_paths() -> None:
    out = redact(r"reading C:\Users\Dung Ba\Documents\video.mp4")
    assert "Dung Ba" not in out


def test_structured_errors_carry_an_action() -> None:
    e = DubbingError("something broke", stage="tts", component="google",
                     action="Check your API key.")
    text = e.render()
    assert "Stage:" in text and "Cause:" in text and "Action:" in text
    assert e.to_dict()["action"] == "Check your API key."
