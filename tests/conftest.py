"""Shared test fixtures."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
sys.path.insert(0, str(ROOT))


def _ensure_fixtures() -> None:
    if not (FIXTURES / "sample.mp4").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_fixtures.py")],
                       check=True, capture_output=True)
    if not (FIXTURES / "two_speakers_music.mp4").exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_speech_fixture.py")],
            check=True, capture_output=True)


@pytest.fixture(scope="session", autouse=True)
def fixtures() -> Path:
    _ensure_fixtures()
    return FIXTURES


@pytest.fixture(scope="session")
def speech_video(fixtures: Path) -> Path:
    return fixtures / "two_speakers_music.mp4"


@pytest.fixture(scope="session")
def clean_video(fixtures: Path) -> Path:
    return fixtures / "two_speakers_clean.mp4"


@pytest.fixture(scope="session")
def transcript_srt(fixtures: Path) -> Path:
    return fixtures / "two_speakers.srt"


@pytest.fixture(scope="session")
def vietnamese_srt(fixtures: Path) -> Path:
    return fixtures / "two_speakers_vi.srt"


@pytest.fixture
def config():
    from app.config.settings import AppConfig
    return AppConfig()


@pytest.fixture
def offline_config(tmp_path):
    """A config that runs with no network, no models and no API keys."""
    from app.config.settings import AppConfig
    return AppConfig.load(None, {
        "asr": {"engine": "transcript_file"},
        "alignment": {"enabled": False},
        "diarization": {"engine": "spectral"},
        "translation": {"provider": "passthrough", "context_prepass": False},
        "tts": {"provider": "espeak", "fallback": "none"},
        "vad": {"engine": "webrtc", "fallback": "energy"},
        "separation": {"mode": "skip"},
        "runtime": {"work_dir": str(tmp_path / "work")},
    })
