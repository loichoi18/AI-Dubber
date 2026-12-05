"""Gemini and VieNeu TTS providers, plus the fallback chain.

Neither engine's network/model path runs here; what is tested is the contract
every engine must honour — voice enumeration, PCM/array handling, error
actionability, and that the factory degrades in the right order.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from app.config.settings import Secrets, TTSConfig
from app.core.errors import EngineUnavailableError, TTSError
from app.core.models import Gender
from app.tts.engines import build_tts
from app.tts.gemini import (MODEL_CANDIDATES, PREBUILT_VOICES, GeminiTTS,
                            _extract_pcm, _write_wav, pcm_duration)
from app.tts.vieneu import (VieNeuTTS, _guess_gender, _guess_region,
                            _split_label, _unpack_preset)


# ══════════════════════════════════════════════════════════ Gemini ══════════

def test_gemini_requires_a_key() -> None:
    pytest.importorskip("google.genai",
                        reason="google-genai not installed; the import error "
                               "correctly fires before the key check")
    s = Secrets()
    s._values["gemini"] = None
    with pytest.raises(EngineUnavailableError) as ei:
        GeminiTTS(TTSConfig(provider="gemini"), s)
    assert "aistudio.google.com" in ei.value.action, \
        "the error must tell the user where to get a free key"
    assert "billing" in ei.value.action.lower()


def test_gemini_missing_package_is_reported_before_the_key() -> None:
    """Whichever prerequisite is missing, the message must name that one."""
    s = Secrets()
    s._values["gemini"] = None
    try:
        import google.genai  # noqa: F401
        pytest.skip("google-genai is installed in this environment")
    except ImportError:
        pass
    with pytest.raises(EngineUnavailableError) as ei:
        GeminiTTS(TTSConfig(provider="gemini"), s)
    assert "google-genai" in ei.value.cause


def test_gemini_voice_pool_is_usable_for_assignment() -> None:
    """Voice assignment needs both genders and several pitch bands to work."""
    voices = [(n, g, b) for n, g, b in PREBUILT_VOICES]
    assert len(voices) == 30
    genders = {g for _, g, _ in voices}
    assert Gender.MALE in genders and Gender.FEMALE in genders
    assert {"low", "mid", "high"} == {b for _, _, b in voices}
    assert len({n for n, _, _ in voices}) == 30, "voice names must be unique"


def test_gemini_model_candidates_are_flash_class() -> None:
    """The free tier covers Flash-class TTS; a Pro default would surprise-bill."""
    assert MODEL_CANDIDATES, "there must be at least one candidate"
    assert "flash" in MODEL_CANDIDATES[0].lower()


def test_raw_pcm_is_wrapped_into_a_readable_wav(tmp_path: Path) -> None:
    """Gemini returns headerless PCM; the pipeline needs a real container."""
    samples = (np.sin(np.arange(24000) * 0.05) * 8000).astype("<i2")
    out = _write_wav(tmp_path / "a.wav", samples.tobytes())
    with wave.open(str(out), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 24000


def test_existing_riff_payload_is_not_double_wrapped(tmp_path: Path) -> None:
    src = tmp_path / "src.wav"
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
        wf.writeframes(np.zeros(1000, dtype="<i2").tobytes())
    out = _write_wav(tmp_path / "out.wav", src.read_bytes())
    with wave.open(str(out), "rb") as wf:
        assert wf.getnframes() == 1000


def test_empty_payload_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(TTSError):
        _write_wav(tmp_path / "a.wav", b"\x00\x01")


def test_pcm_duration_matches_the_sample_count() -> None:
    assert pcm_duration(np.zeros(24000, dtype="<i2").tobytes()) == pytest.approx(1.0)


class _Blob:
    def __init__(self, data): self.data = data


class _Part:
    def __init__(self, data=None): self.inline_data = _Blob(data) if data else None


class _Content:
    def __init__(self, parts): self.parts = parts


class _Cand:
    def __init__(self, parts): self.content = _Content(parts)


class _Resp:
    def __init__(self, parts, text=None): self.candidates = [_Cand(parts)]; self.text = text


def test_extract_pcm_finds_the_audio_part() -> None:
    assert _extract_pcm(_Resp([_Part(), _Part(b"audio-bytes")])) == b"audio-bytes"


def test_extract_pcm_reports_a_text_only_response() -> None:
    """A text part means the model answered the prompt instead of reading it —
    the message must say so rather than yielding silence."""
    with pytest.raises(RuntimeError) as ei:
        _extract_pcm(_Resp([_Part()], text="I cannot do that"))
    assert "no audio" in str(ei.value)
    assert "cannot do that" in str(ei.value)


# ══════════════════════════════════════════════════════════ VieNeu ══════════

def test_vieneu_missing_package_names_the_install_and_the_licence() -> None:
    engine = VieNeuTTS(TTSConfig(provider="vieneu"))
    try:
        import vieneu  # noqa: F401
        pytest.skip("vieneu is installed in this environment")
    except ImportError:
        pass
    with pytest.raises(EngineUnavailableError) as ei:
        engine._load()
    assert "pip install vieneu" in ei.value.action
    assert "Apache" in ei.value.action


@pytest.mark.parametrize("entry,expected_id", [
    (("Minh Quân", "minh-quan"), "minh-quan"),
    ("HaiDang", "HaiDang"),
    ({"label": "Lan Anh", "id": "lan-anh"}, "lan-anh"),
    ({"name": "Thu Ha"}, "Thu Ha"),
    (["Solo"], "Solo"),
])
def test_preset_unpacking_tolerates_shapes(entry, expected_id: str) -> None:
    """The package's return shape is not contractual across versions."""
    _, vid = _unpack_preset(entry)
    assert vid == expected_id


def test_preset_unpacking_rejects_junk() -> None:
    assert _unpack_preset(None) == (None, None)
    assert _unpack_preset(()) == (None, None)


# Real labels as the installed package emits them:
#     "{name} — {gender} · {region} · {style}"
REAL_LABELS = [
    ("Adam bựa — Nam · Bắc · Phong cách tự nhiên",      Gender.MALE,   "north"),
    ("Trúc Ly — Nữ · Bắc · Phong cách tự nhiên",        Gender.FEMALE, "north"),
    ("Thùy Dung — Nữ · Nam · Phong cách tin tức",       Gender.FEMALE, "south"),
    ("Quang Sơn — Nam · Trung · Phong cách tự nhiên",   Gender.MALE,   "central"),
    ("Ngọc Trân — Nữ · Trung · Phong cách tự nhiên",    Gender.FEMALE, "central"),
]


@pytest.mark.parametrize("label,gender,region", REAL_LABELS)
def test_real_preset_labels_parse_correctly(label, gender, region) -> None:
    assert _guess_gender(label) == gender
    assert _guess_region(label) == region


def test_nam_is_disambiguated_between_gender_and_region() -> None:
    """The bug this guards: Vietnamese "Nam" means both "male" and "South".

    A substring search would label every male Northern voice as Southern, so the
    fields must be read by position.
    """
    male_north = "Hải Đăng — Nam · Bắc · Phong cách tự nhiên"
    assert _guess_gender(male_north) == Gender.MALE
    assert _guess_region(male_north) == "north", \
        "the gender word 'Nam' must not be read as the region 'South'"

    female_south = "Thùy Dung — Nữ · Nam · Phong cách tin tức"
    assert _guess_gender(female_south) == Gender.FEMALE
    assert _guess_region(female_south) == "south"


def test_unstructured_label_degrades_safely() -> None:
    """Without the structured fields, guess only from unambiguous markers."""
    assert _guess_gender("SomeVoice") == Gender.UNKNOWN
    assert _guess_region("SomeVoice") is None
    # A bare "Nam" is too ambiguous to assign a region to.
    assert _guess_region("Nam") is None


def test_label_splitting() -> None:
    name, fields = _split_label("Trúc Ly — Nữ · Bắc · Phong cách tự nhiên")
    assert name == "Trúc Ly"
    assert fields[:2] == ["Nữ", "Bắc"]
    assert _split_label("PlainName") == ("PlainName", [])


# ═══════════════════════════════════════════════════ fallback chain ═════════

def test_chain_ends_at_espeak_so_a_run_always_has_a_voice() -> None:
    """Every credentialled engine unavailable must still yield a working voice."""
    s = Secrets()
    for k in ("gemini", "google_tts", "elevenlabs"):
        s._values[k] = None
    cfg = TTSConfig(provider="google", fallback="gemini")
    engine = build_tts(cfg, s)
    assert engine.name in ("vieneu", "espeak")


def test_unknown_provider_is_reported_clearly() -> None:
    from app.tts.engines import _construct
    with pytest.raises(EngineUnavailableError) as ei:
        _construct("nope", TTSConfig(), Secrets())
    assert "vieneu" in ei.value.action and "gemini" in ei.value.action


def test_espeak_is_reachable_without_any_credentials() -> None:
    import shutil
    if not (shutil.which("espeak-ng") or shutil.which("espeak")):
        pytest.skip("espeak-ng not installed")
    s = Secrets()
    for k in list(s.ENV_KEYS):
        s._values[k] = None
    engine = build_tts(TTSConfig(provider="espeak", fallback="none"), s)
    assert engine.name == "espeak"


def test_free_providers_need_no_billing_credential() -> None:
    """Guards the property the user actually cares about: vieneu and espeak must
    never require a paid credential to construct."""
    from app.tts.engines import _construct
    s = Secrets()
    for k in list(s.ENV_KEYS):
        s._values[k] = None
    for provider in ("vieneu", "espeak"):
        try:
            _construct(provider, TTSConfig(provider=provider), s)
        except EngineUnavailableError as e:
            # Acceptable only when the dependency is absent — never for credentials.
            assert "key" not in e.cause.lower() and "credential" not in e.cause.lower(), \
                f"{provider} must not require credentials: {e.cause}"
