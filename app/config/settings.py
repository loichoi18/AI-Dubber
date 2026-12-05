"""Configuration: YAML file + environment overrides + secrets from .env.

Secrets never appear in the config object's repr or in any log; `redacted()`
is the only way to print them.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from app.core.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


# ── sections ────────────────────────────────────────────────────────────────

class MediaConfig(BaseModel):
    output_format: str = "mp4"
    analysis_sample_rate: int = 16000       # AI stages: Whisper/Silero/pyannote
    analysis_channels: int = 1
    master_sample_rate: int = 48000         # mixing/output
    master_channels: int = 2
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    allow_video_reencode: bool = False      # default: -c:v copy, never re-encode
    reencode_crf: int = 18
    reencode_preset: str = "medium"
    preserve_metadata: bool = True
    faststart: bool = True


class SeparationConfig(BaseModel):
    mode: Literal["auto", "force", "skip"] = "auto"
    engine: str = "demucs"
    model: str = "htdemucs"
    segment: int = 7                        # keeps Demucs under ~3 GB VRAM
    device: str = "auto"
    probe_window_s: float = 30.0
    background_threshold: float = 0.10      # R below this → Option A


class VADConfig(BaseModel):
    engine: Literal["silero", "webrtc", "energy"] = "silero"
    fallback: Literal["webrtc", "energy", "none"] = "webrtc"
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 300
    speech_pad_ms: int = 100
    webrtc_aggressiveness: int = 2


class ASRConfig(BaseModel):
    engine: Literal["faster_whisper", "transcript_file"] = "faster_whisper"
    model: str = "large-v3"
    compute_type: str = "int8_float16"      # ~2.9 GB — fits 6 GB VRAM
    device: str = "auto"
    language: str = "en"
    beam_size: int = 5
    vad_filter: bool = True
    condition_on_previous_text: bool = False  # reduces hallucination loops
    word_timestamps: bool = True
    transcript_path: str | None = None      # for engine=transcript_file


class AlignmentConfig(BaseModel):
    enabled: bool = True
    engine: Literal["whisperx", "none"] = "whisperx"
    device: str = "auto"
    model: str | None = None                # None → torchaudio default for lang


class DiarizationConfig(BaseModel):
    enabled: bool = True
    engine: Literal["pyannote", "spectral"] = "pyannote"
    fallback: Literal["spectral", "none"] = "spectral"
    model: str = "pyannote/speaker-diarization-3.1"
    device: str = "auto"
    min_speakers: int | None = None
    max_speakers: int | None = None


class TranslationConfig(BaseModel):
    provider: Literal["gemini", "anthropic", "openai", "passthrough"] = "gemini"
    # "auto" probes the live model list and picks a current Flash-class model.
    # Hardcoding an id rots: model names change between releases and a stale one
    # fails with an opaque 404.
    model: str = "auto"
    window_size: int = 10
    window_stride: int = 7                  # 3 segments of overlap
    context_prepass: bool = True
    max_retries: int = 3
    temperature: float = 0.3
    target_language: str = "vi"


class TTSConfig(BaseModel):
    # vieneu  — fully local, Apache 2.0, 48 kHz, no key, no limits, no charges
    # gemini  — free tier on the Gemini Developer API, only needs GEMINI_API_KEY
    # google  — Cloud TTS Chirp 3 HD; best pace control, but needs billing on file
    provider: Literal["vieneu", "gemini", "google", "elevenlabs", "espeak"] = "vieneu"
    # Degrade to a real local voice before the robotic espeak fallback.
    fallback: Literal["vieneu", "gemini", "espeak", "none"] = "vieneu"
    voices_file: str = "configs/voices_vi.yaml"
    sample_rate: int = 24000
    max_retries: int = 3
    concurrency: int = 4
    google_voice_prefix: str = "vi-VN-Chirp3-HD-"
    elevenlabs_model: str = "eleven_multilingual_v2"
    gemini_tts_model: str = ""      # blank → probe for an available TTS model
    # espeak-ng speaking rate in words/minute. The Vietnamese voice runs
    # markedly slower on Windows than on Linux, so this is tunable rather
    # than hardcoded. Measure with scripts/calibrate_syllable_rate.py.
    espeak_base_wpm: int = 150


class TimingConfig(BaseModel):
    max_speed: float = 1.15                 # absolute hard cap
    min_speed: float = 0.85
    max_pace: float = 1.10                  # preferred lever: TTS-side
    min_pace: float = 0.90
    max_stretch: float = 1.10               # transparent post-hoc stretch
    hard_stretch: float = 1.15
    max_rewrites: int = 3
    tolerance_s: float = 0.15
    borrow_before_s: float = 0.30
    borrow_after_s: float = 0.50
    vi_syllable_rate: float = 5.8           # CALIBRATE: scripts/calibrate_syllable_rate.py
    vi_syllable_intercept: float = 0.0
    pause_allowance: float = 0.12
    stretch_engine: Literal["rubberband", "atempo"] = "rubberband"
    enable_split: bool = True


class MixingConfig(BaseModel):
    target_lufs: float = -16.0
    true_peak_db: float = -1.0
    loudness_range: float = 11.0
    background_gain_db: float = -3.0
    duck_threshold: float = 0.05
    duck_ratio: float = 6.0
    duck_attack_ms: int = 20
    duck_release_ms: int = 400
    dialogue_highpass_hz: int = 80
    background_highpass_hz: int = 40
    presence_eq_db: float = 2.0
    compressor_threshold_db: float = -18.0
    compressor_ratio: float = 3.0


class RuntimeConfig(BaseModel):
    work_dir: str = "work"
    keep_work: bool = True
    cleanup_stems: bool = False
    fully_local: bool = False
    commercial_safe: bool = False
    emit_subtitles: bool = False
    max_vram_gb: float = 6.0


class AppConfig(BaseModel):
    media: MediaConfig = Field(default_factory=MediaConfig)
    separation: SeparationConfig = Field(default_factory=SeparationConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    alignment: AlignmentConfig = Field(default_factory=AlignmentConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    timing: TimingConfig = Field(default_factory=TimingConfig)
    mixing: MixingConfig = Field(default_factory=MixingConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @classmethod
    def load(cls, path: Path | str | None = None,
             overrides: dict[str, Any] | None = None) -> "AppConfig":
        data: dict[str, Any] = {}
        p = Path(path) if path else DEFAULT_CONFIG
        if p.exists():
            try:
                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as e:
                raise ConfigError(f"could not parse {p}: {e}", stage="config",
                                  action="Fix the YAML syntax.") from e
        elif path is not None:
            raise ConfigError(f"config file not found: {p}", stage="config",
                              action="Check the --config path, or omit it to use defaults.")
        if overrides:
            data = _deep_merge(data, overrides)
        try:
            return cls.model_validate(data)
        except Exception as e:
            raise ConfigError(f"invalid configuration: {e}", stage="config",
                              action="Compare your config against configs/default.yaml.") from e


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


# ── secrets ─────────────────────────────────────────────────────────────────

class Secrets:
    """API credentials, loaded from the environment / .env. Never logged."""

    ENV_KEYS = {
        "gemini": "GEMINI_API_KEY",
        "google_tts": "GOOGLE_APPLICATION_CREDENTIALS",
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "elevenlabs": "ELEVENLABS_API_KEY",
        "hf": "HF_TOKEN",
    }

    def __init__(self, env_file: Path | str | None = None) -> None:
        self._load_env_file(env_file)
        self._values = {k: os.getenv(v) for k, v in self.ENV_KEYS.items()}

    @staticmethod
    def _load_env_file(env_file: Path | str | None) -> None:
        try:
            from dotenv import load_dotenv
        except ImportError:
            return
        p = Path(env_file) if env_file else REPO_ROOT / ".env"
        if p.exists():
            load_dotenv(p, override=False)

    def get(self, name: str) -> str | None:
        return self._values.get(name) or os.getenv(self.ENV_KEYS.get(name, ""))

    def require(self, name: str, *, stage: str, component: str) -> str:
        val = self.get(name)
        if not val:
            env = self.ENV_KEYS.get(name, name.upper())
            raise ConfigError(
                f"missing credential for '{name}'",
                stage=stage, component=component,
                action=(f"Set {env} in your .env file (copy .env.example to .env). "
                        f"Or choose an engine that does not need it."),
            )
        return val

    def redacted(self) -> dict[str, str | None]:
        return {k: ("***set***" if self.get(k) else None) for k in self.ENV_KEYS}

    def __repr__(self) -> str:
        return f"Secrets({self.redacted()})"
