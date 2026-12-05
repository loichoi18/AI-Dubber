"""Source separation decision logic.

Demucs itself is not exercised here (it needs model weights and a GPU), but the
Option A / Option C decision is pure signal analysis and is fully testable with
synthetic stems.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio.separation import _sum_background, background_energy_ratio
from app.config.settings import SeparationConfig
from app.core.models import SeparationOption


def _write(path: Path, data: np.ndarray, sr: int = 48000) -> Path:
    sf.write(str(path), data.astype("float32"), sr)
    return path


def _tone(freq: float, seconds: float, amp: float, sr: int = 48000) -> np.ndarray:
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False)
    return amp * np.sin(2 * np.pi * freq * t)


def test_speech_only_gives_a_low_background_ratio(tmp_path: Path) -> None:
    """A talking head should be detected and routed to Option A."""
    stems = {
        "vocals": _write(tmp_path / "v.wav", _tone(200, 2.0, 0.5)),
        "drums": _write(tmp_path / "d.wav", np.zeros(96000)),
        "bass": _write(tmp_path / "b.wav", np.zeros(96000)),
        "other": _write(tmp_path / "o.wav", _tone(100, 2.0, 0.001)),
    }
    assert background_energy_ratio(stems) < 0.10


def test_music_bed_gives_a_high_background_ratio(tmp_path: Path) -> None:
    """Content with music must be routed to Option C so the score survives."""
    stems = {
        "vocals": _write(tmp_path / "v.wav", _tone(200, 2.0, 0.3)),
        "drums": _write(tmp_path / "d.wav", _tone(80, 2.0, 0.3)),
        "bass": _write(tmp_path / "b.wav", _tone(60, 2.0, 0.3)),
        "other": _write(tmp_path / "o.wav", _tone(400, 2.0, 0.2)),
    }
    assert background_energy_ratio(stems) > 0.10


def test_silent_input_does_not_divide_by_zero(tmp_path: Path) -> None:
    stems = {
        "vocals": _write(tmp_path / "v.wav", np.zeros(48000)),
        "drums": _write(tmp_path / "d.wav", np.zeros(48000)),
    }
    assert background_energy_ratio(stems) == 0.0


def test_background_is_the_sum_of_non_vocal_stems(tmp_path: Path) -> None:
    stems = {
        "drums": _write(tmp_path / "d.wav", _tone(80, 1.0, 0.2)),
        "bass": _write(tmp_path / "b.wav", _tone(60, 1.0, 0.2)),
        "other": _write(tmp_path / "o.wav", _tone(400, 1.0, 0.2)),
    }
    out = _sum_background(stems, tmp_path / "bg.wav")
    assert out.exists()
    data, sr = sf.read(str(out))
    assert data.ndim == 2 and data.shape[1] == 2, "background must be stereo"
    assert np.max(np.abs(data)) <= 1.0, "summed stems must not clip"


def test_skip_mode_selects_option_a(tmp_path: Path) -> None:
    from app.audio.separation import decide_and_separate
    src = _write(tmp_path / "m.wav", _tone(200, 1.0, 0.5))
    decision = decide_and_separate(src, tmp_path / "w",
                                   SeparationConfig(mode="skip"))
    assert decision.option == SeparationOption.A_REPLACE_ALL
    assert "disabled" in decision.rationale


def test_missing_demucs_degrades_rather_than_failing(tmp_path: Path,
                                                     monkeypatch) -> None:
    """An optional feature must never block the core MVP path."""
    import app.audio.separation as sep
    monkeypatch.setattr(sep, "_demucs_available", lambda: False)
    src = _write(tmp_path / "m.wav", _tone(200, 1.0, 0.5))
    decision = sep.decide_and_separate(src, tmp_path / "w",
                                       SeparationConfig(mode="auto"))
    assert decision.option == SeparationOption.A_REPLACE_ALL
    assert decision.engine == "unavailable"


def test_threshold_is_configurable() -> None:
    assert SeparationConfig().background_threshold == 0.10
    assert SeparationConfig(background_threshold=0.25).background_threshold == 0.25
