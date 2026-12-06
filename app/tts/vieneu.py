"""VieNeu-TTS — fully local Vietnamese synthesis.

This is the zero-cost, zero-limit, permissively-licensed option: Apache 2.0,
Vietnamese-native, 48 kHz, with preset voices across Northern, Central and
Southern accents, and a torch-free ONNX CPU path so it does not compete with
Whisper for the 6 GB of VRAM.

Unlike the espeak fallback, this is a real neural voice and is suitable for
actual output. Unlike Gemini or Cloud TTS it has no API key, no rate limit and
no possibility of being charged — which makes it the right default for anyone
who wants to be certain no bill can appear.

Pace: the installed build may or may not expose a speed argument on `infer`,
so the engine introspects the signature once and reports `supports_pace`
accordingly, falling back to a post-hoc stretch when it does not.
"""
from __future__ import annotations

import inspect
from pathlib import Path

from app.config.settings import Secrets, TTSConfig
from app.core.errors import EngineUnavailableError, TTSError
from app.core.logging import get_logger
from app.core.models import Gender
from app.tts.base import TTSEngine, TTSResult, Voice

NATIVE_RATE = 48000

# VieNeu preset labels are structured:
#     "{name} — {gender} · {region} · {style}"
# e.g. "Hải Đăng — Nam · Bắc · Phong cách tự nhiên"
#
# Parsing positionally matters: Vietnamese "Nam" means BOTH "male" (gender) and
# "South" (region). A substring search would label every male Northern voice as
# Southern, so the gender and region fields are read by position, not by keyword.
_LABEL_SPLIT = ("—", "-", "–")
_FIELD_SPLIT = ("·", "•", "|")

_GENDER_WORDS = {"nam": Gender.MALE, "nữ": Gender.FEMALE, "nu": Gender.FEMALE,
                 "male": Gender.MALE, "female": Gender.FEMALE}
_REGION_WORDS = {"bắc": "north", "bac": "north", "trung": "central",
                 "nam": "south", "north": "north", "central": "central",
                 "south": "south"}


def _split_label(label: str) -> tuple[str, list[str]]:
    """Return (name, [field, ...]) from a structured preset label."""
    rest = ""
    name = label
    for sep in _LABEL_SPLIT:
        if sep in label:
            name, rest = label.split(sep, 1)
            break
    fields: list[str] = []
    if rest:
        chunk = rest
        for sep in _FIELD_SPLIT:
            if sep in chunk:
                fields = [f.strip() for f in chunk.split(sep) if f.strip()]
                break
        if not fields:
            fields = [chunk.strip()]
    return name.strip(), fields


class VieNeuTTS(TTSEngine):
    name = "vieneu"
    supports_pace = False            # re-evaluated in _load()
    native_sample_rate = NATIVE_RATE

    def __init__(self, cfg: TTSConfig, secrets: Secrets | None = None) -> None:
        self.cfg = cfg
        self._engine = None
        self._speed_kwarg: str | None = None
        self._voices: list[Voice] | None = None

    # ── lifecycle ──
    def _load(self) -> None:
        if self._engine is not None:
            return
        try:
            from vieneu import Vieneu
        except ImportError as e:
            raise EngineUnavailableError(
                "the 'vieneu' package is not installed",
                stage="tts", component="vieneu",
                action=("pip install vieneu  — Apache 2.0, runs locally on CPU, "
                        "no API key and no usage limits."),
            ) from e

        log = get_logger()
        try:
            # Prefer the torch-free ONNX backend: it runs fine on CPU and never
            # collides with the torch/transformers versions WhisperX pins.
            # Older builds have no `backend` argument, hence the fallback.
            try:
                self._engine = Vieneu(backend="onnx")
            except TypeError:
                self._engine = Vieneu()
        except Exception as e:
            raise EngineUnavailableError(
                f"could not initialise VieNeu-TTS: {e}",
                stage="tts", component="vieneu",
                action=("Model weights download on first use — check network "
                        "access and free disk space. Set HF_HOME to a drive "
                        "with room if your system drive is full."),
            ) from e

        # Discover whether this build can control speaking rate natively.
        for name in ("speed", "rate", "speaking_rate", "tempo"):
            try:
                if name in inspect.signature(self._engine.infer).parameters:
                    self._speed_kwarg = name
                    break
            except (TypeError, ValueError):
                break
        type(self).supports_pace = self._speed_kwarg is not None
        log.info("tts", f"VieNeu-TTS ready (48 kHz, local"
                        f"{', native pace via ' + self._speed_kwarg if self._speed_kwarg else ', pace via time-stretch'})")

    # ── voices ──
    def list_voices(self) -> list[Voice]:
        if self._voices is not None:
            return self._voices
        self._load()
        try:
            presets = self._engine.list_preset_voices()
        except Exception as e:
            raise EngineUnavailableError(
                f"could not list VieNeu preset voices: {e}",
                stage="tts", component="vieneu",
                action="Check the installed 'vieneu' version exposes list_preset_voices().",
            ) from e

        voices: list[Voice] = []
        for entry in presets or []:
            label, voice_id = _unpack_preset(entry)
            if not voice_id:
                continue
            voices.append(Voice(
                id=voice_id,
                gender=_guess_gender(label or voice_id),
                pitch_band="mid",
                region=_guess_region(label or voice_id),
                label=label or voice_id,
            ))
        if not voices:
            raise EngineUnavailableError(
                "VieNeu-TTS reported no preset voices",
                stage="tts", component="vieneu",
                action="Upgrade with: pip install -U vieneu")

        # Spread the pitch bands so voice assignment can distinguish speakers
        # even though the package does not publish per-voice pitch.
        for i, v in enumerate(voices):
            v.pitch_band = ("low", "mid", "high")[i % 3]
        self._voices = voices
        return voices

    # ── synthesis ──
    def generate(self, text: str, voice_id: str, output_path: Path,
                 *, pace: float = 1.0, pitch: float = 0.0) -> TTSResult:
        if not text or not text.strip():
            raise TTSError("cannot synthesise empty text", stage="tts",
                           component="vieneu",
                           action="Check the translation stage produced text.")
        self._load()

        kwargs: dict = {}
        native_pace = False
        if self._speed_kwarg and abs(pace - 1.0) > 1e-3:
            kwargs[self._speed_kwarg] = pace
            native_pace = True

        try:
            audio = self._engine.infer(text, voice=voice_id, **kwargs)
        except TypeError:
            # The build rejected our speed kwarg after all — retry cleanly and
            # fall back to stretching.
            try:
                audio = self._engine.infer(text, voice=voice_id)
                native_pace = False
            except Exception as e:
                raise _synth_error(e, voice_id, text) from e
        except Exception as e:
            raise _synth_error(e, voice_id, text) from e

        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._engine.save(audio, str(output_path))
        except Exception:
            # Fall back to writing the array ourselves if save() is unavailable.
            from app.audio.io import write
            write(output_path, audio, NATIVE_RATE, subtype="PCM_16")

        self._validate(output_path, text, self.name, voice_id)

        if not native_pace and abs(pace - 1.0) > 1e-3:
            from app.audio.timestretch import time_stretch
            tmp = output_path.with_name(output_path.stem + "_paced.wav")
            time_stretch(output_path, tmp, pace)
            tmp.replace(output_path)

        return TTSResult(path=output_path,
                         duration_s=self._measure(output_path),
                         engine=self.name, voice_id=voice_id, pace=pace,
                         characters=len(text))


# ── helpers ─────────────────────────────────────────────────────────────────

def _unpack_preset(entry) -> tuple[str | None, str | None]:
    """list_preset_voices() returns (label, id) pairs, but be tolerant."""
    if isinstance(entry, str):
        return entry, entry
    if isinstance(entry, dict):
        vid = entry.get("id") or entry.get("voice") or entry.get("name")
        return entry.get("label") or vid, vid
    if isinstance(entry, (tuple, list)):
        if len(entry) >= 2:
            return str(entry[0]), str(entry[1])
        if len(entry) == 1:
            return str(entry[0]), str(entry[0])
    return None, None


def _guess_gender(label: str) -> Gender:
    """Gender from the FIRST descriptor field, never a substring search."""
    _, fields = _split_label(label)
    if fields:
        first = fields[0].strip().lower()
        if first in _GENDER_WORDS:
            return _GENDER_WORDS[first]
    # Unstructured label: fall back to explicit markers only.
    low = label.lower()
    if "nữ" in low or "female" in low or "(f)" in low:
        return Gender.FEMALE
    if "male" in low or "(m)" in low:
        return Gender.MALE
    return Gender.UNKNOWN


def _guess_region(label: str) -> str | None:
    """Region from the SECOND descriptor field.

    Read positionally because "Nam" is ambiguous — it is the gender word for
    male and the region word for South.
    """
    _, fields = _split_label(label)
    if len(fields) >= 2:
        second = fields[1].strip().lower()
        if second in _REGION_WORDS:
            return _REGION_WORDS[second]
    # Unstructured label: only unambiguous region words are safe.
    low = label.lower()
    for needle, region in (("bắc", "north"), ("trung", "central"),
                           ("hà nội", "north"), ("huế", "central"),
                           ("sài gòn", "south")):
        if needle in low:
            return region
    return None


def _synth_error(e: Exception, voice_id: str, text: str) -> TTSError:
    return TTSError(
        f"VieNeu-TTS synthesis failed: {e}",
        stage="tts", component="vieneu",
        context={"voice": voice_id, "text": text[:60]},
        action=("Check the voice id exists (python -m app voices --tts vieneu). "
                "If the model failed to load, ensure there is disk space for "
                "the weights."),
    )
