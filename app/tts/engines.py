"""TTS engines: Google Chirp 3 HD, ElevenLabs, espeak-ng.

Google Chirp 3 HD is the MVP default for one decisive reason: pace control is
supported for vi-VN. Note that pause control and custom pronunciation are NOT
supported for Vietnamese, which is why numbers and abbreviations are expanded
to words during translation rather than handled with SSML here.

espeak-ng is the offline engine. It is formant-synthesis — robotic, clearly not
production quality — but it is genuine Vietnamese synthesis with real Northern,
Central and Southern voices, so it exercises the timing and mixing stages
honestly on a machine with no API keys.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from app.config.settings import Secrets, TTSConfig
from app.core.errors import EngineUnavailableError, TTSError
from app.core.logging import get_logger
from app.core.models import Gender
from app.media.ffmpeg import ffmpeg
from app.tts.base import TTSEngine, TTSResult, Voice
from app.utils.retry import with_retry


# ═════════════════════════════════════════════════ Google Chirp 3 HD ════════

class GoogleTTS(TTSEngine):
    name = "google"
    supports_pace = True             # confirmed supported for vi-VN
    native_sample_rate = 24000

    def __init__(self, cfg: TTSConfig, secrets: Secrets) -> None:
        self.cfg = cfg
        try:
            from google.cloud import texttospeech
        except ImportError as e:
            raise EngineUnavailableError(
                "google-cloud-texttospeech is not installed",
                stage="tts", component="google",
                action="pip install google-cloud-texttospeech",
            ) from e
        creds = secrets.get("google_tts")
        if not creds:
            raise EngineUnavailableError(
                "Google Cloud credentials are not configured",
                stage="tts", component="google",
                action=("Set GOOGLE_APPLICATION_CREDENTIALS in .env to the path "
                        "of your service-account JSON, or choose another "
                        "tts.provider."),
            )
        self._tts = texttospeech
        self._client = texttospeech.TextToSpeechClient()

    def list_voices(self) -> list[Voice]:
        """Enumerate live vi-VN voices — never hardcode a vendor catalogue."""
        try:
            resp = self._client.list_voices(language_code="vi-VN")
        except Exception as e:
            raise EngineUnavailableError(
                f"could not list Vietnamese voices: {e}",
                stage="tts", component="google",
                action="Check credentials and that the API is enabled.",
            ) from e
        out: list[Voice] = []
        for v in resp.voices:
            if self.cfg.google_voice_prefix and \
                    not v.name.startswith(self.cfg.google_voice_prefix):
                continue
            gender = {1: Gender.MALE, 2: Gender.FEMALE}.get(
                int(v.ssml_gender), Gender.UNKNOWN)
            out.append(Voice(id=v.name, gender=gender, label=v.name))
        return out

    def generate(self, text: str, voice_id: str, output_path: Path,
                 *, pace: float = 1.0, pitch: float = 0.0) -> TTSResult:
        ts = self._tts

        def call() -> bytes:
            resp = self._client.synthesize_speech(
                input=ts.SynthesisInput(text=text),
                voice=ts.VoiceSelectionParams(language_code="vi-VN",
                                              name=voice_id),
                audio_config=ts.AudioConfig(
                    audio_encoding=ts.AudioEncoding.LINEAR16,
                    sample_rate_hertz=self.cfg.sample_rate,
                    speaking_rate=max(0.25, min(4.0, pace)),
                    pitch=max(-20.0, min(20.0, pitch)),
                ),
            )
            return resp.audio_content

        try:
            audio = with_retry(call, attempts=self.cfg.max_retries,
                               stage="tts", what=f"Google synth ({voice_id})")
        except Exception as e:
            raise TTSError(
                f"Google TTS synthesis failed: {e}",
                stage="tts", component="google",
                context={"voice": voice_id, "text": text[:60]},
                action="Check quota, credentials, and that the voice exists.",
            ) from e

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(audio)
        self._validate(output_path, text, self.name, voice_id)
        return TTSResult(path=output_path, duration_s=self._measure(output_path),
                         engine=self.name, voice_id=voice_id, pace=pace,
                         characters=len(text))


# ═══════════════════════════════════════════════════════ ElevenLabs ═════════

class ElevenLabsTTS(TTSEngine):
    name = "elevenlabs"
    supports_pace = False            # no direct rate parameter
    native_sample_rate = 44100

    def __init__(self, cfg: TTSConfig, secrets: Secrets) -> None:
        self.cfg = cfg
        try:
            from elevenlabs.client import ElevenLabs
        except ImportError as e:
            raise EngineUnavailableError(
                "elevenlabs is not installed",
                stage="tts", component="elevenlabs",
                action="pip install elevenlabs",
            ) from e
        key = secrets.require("elevenlabs", stage="tts", component="elevenlabs")
        self._client = ElevenLabs(api_key=key)

    def list_voices(self) -> list[Voice]:
        try:
            resp = self._client.voices.get_all()
        except Exception as e:
            raise EngineUnavailableError(
                f"could not list ElevenLabs voices: {e}",
                stage="tts", component="elevenlabs",
                action="Check ELEVENLABS_API_KEY.",
            ) from e
        out: list[Voice] = []
        for v in resp.voices:
            labels = getattr(v, "labels", {}) or {}
            g = str(labels.get("gender", "")).lower()
            gender = Gender.MALE if g == "male" else (
                Gender.FEMALE if g == "female" else Gender.UNKNOWN)
            out.append(Voice(id=v.voice_id, gender=gender, label=v.name))
        return out

    def generate(self, text: str, voice_id: str, output_path: Path,
                 *, pace: float = 1.0, pitch: float = 0.0) -> TTSResult:
        def call() -> bytes:
            stream = self._client.text_to_speech.convert(
                voice_id=voice_id, model_id=self.cfg.elevenlabs_model,
                text=text, output_format="mp3_44100_128",
            )
            return b"".join(stream)

        try:
            audio = with_retry(call, attempts=self.cfg.max_retries,
                               stage="tts", what=f"ElevenLabs synth ({voice_id})")
        except Exception as e:
            raise TTSError(
                f"ElevenLabs synthesis failed: {e}",
                stage="tts", component="elevenlabs",
                context={"voice": voice_id, "text": text[:60]},
                action="Check your API key and remaining character quota.",
            ) from e

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".mp3")
        tmp.write_bytes(audio)
        ffmpeg(["-i", str(tmp), "-ar", str(self.cfg.sample_rate), "-ac", "1",
                "-c:a", "pcm_s16le", str(output_path)],
               stage="tts", what="mp3 → wav")
        tmp.unlink(missing_ok=True)
        self._validate(output_path, text, self.name, voice_id)

        # No native rate control, so pace is applied as a post-hoc stretch.
        result_path = output_path
        if abs(pace - 1.0) > 1e-3:
            from app.audio.timestretch import time_stretch
            stretched = output_path.with_name(output_path.stem + "_paced.wav")
            time_stretch(output_path, stretched, pace)
            stretched.replace(output_path)
            result_path = output_path

        return TTSResult(path=result_path,
                         duration_s=self._measure(result_path),
                         engine=self.name, voice_id=voice_id, pace=pace,
                         characters=len(text))


# ═══════════════════════════════════════════════════════════ espeak ═════════

class EspeakTTS(TTSEngine):
    """Offline Vietnamese synthesis via espeak-ng.

    Formant synthesis: intelligible and correctly accented, but obviously
    robotic. It is NOT a production dubbing voice — it exists so the pipeline
    runs end to end with no API keys, and so the timing and mixing stages can
    be validated against real audio durations.
    """
    name = "espeak"
    supports_pace = True             # -s words-per-minute
    native_sample_rate = 22050

    BASE_WPM = 150

    VOICES = [
        Voice(id="vi-north-f", gender=Gender.FEMALE, pitch_band="high",
              region="north", label="Vietnamese Northern (female)",
              engine_params={"voice": "vi", "pitch": 70}),
        Voice(id="vi-north-m", gender=Gender.MALE, pitch_band="low",
              region="north", label="Vietnamese Northern (male)",
              engine_params={"voice": "vi", "pitch": 25}),
        Voice(id="vi-central-f", gender=Gender.FEMALE, pitch_band="mid",
              region="central", label="Vietnamese Central (female)",
              engine_params={"voice": "vi-vn-x-central", "pitch": 65}),
        Voice(id="vi-central-m", gender=Gender.MALE, pitch_band="low",
              region="central", label="Vietnamese Central (male)",
              engine_params={"voice": "vi-vn-x-central", "pitch": 30}),
        Voice(id="vi-south-f", gender=Gender.FEMALE, pitch_band="high",
              region="south", label="Vietnamese Southern (female)",
              engine_params={"voice": "vi-vn-x-south", "pitch": 75}),
        Voice(id="vi-south-m", gender=Gender.MALE, pitch_band="mid",
              region="south", label="Vietnamese Southern (male)",
              engine_params={"voice": "vi-vn-x-south", "pitch": 35}),
    ]

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self._bin:
            raise EngineUnavailableError(
                "espeak-ng is not installed",
                stage="tts", component="espeak",
                action=("Install it — Debian/Ubuntu: `apt install espeak-ng`, "
                        "macOS: `brew install espeak-ng`, "
                        "Windows: https://github.com/espeak-ng/espeak-ng/releases"),
            )
        get_logger().warn("tts", "espeak-ng is a robotic fallback voice, not a "
                                 "production dubbing voice — configure Google "
                                 "or ElevenLabs for real output")

    def list_voices(self) -> list[Voice]:
        return list(self.VOICES)

    def _voice(self, voice_id: str) -> Voice:
        for v in self.VOICES:
            if v.id == voice_id:
                return v
        return self.VOICES[0]

    def generate(self, text: str, voice_id: str, output_path: Path,
                 *, pace: float = 1.0, pitch: float = 0.0) -> TTSResult:
        if not text or not text.strip():
            raise TTSError("cannot synthesise empty text", stage="tts",
                           component="espeak",
                           action="Check the translation stage produced text.")
        voice = self._voice(voice_id)
        base = getattr(self.cfg, 'espeak_base_wpm', self.BASE_WPM)
        wpm = int(round(base * max(0.4, min(3.0, pace))))
        base_pitch = int(voice.engine_params.get("pitch", 50))
        pitch_val = max(0, min(99, base_pitch + int(pitch * 3)))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        raw = output_path.with_name(output_path.stem + "_raw.wav")
        try:
            subprocess.run(
                [self._bin, "-v", str(voice.engine_params.get("voice", "vi")),
                 "-s", str(wpm), "-p", str(pitch_val), "-w", str(raw), text],
                check=True, capture_output=True, timeout=120,
            )
        except subprocess.CalledProcessError as e:
            raise TTSError(
                f"espeak-ng failed: {(e.stderr or b'').decode(errors='replace')[:200]}",
                stage="tts", component="espeak",
                context={"voice": voice_id, "text": text[:60]},
            ) from e
        except subprocess.TimeoutExpired as e:
            raise TTSError("espeak-ng timed out", stage="tts",
                           component="espeak") from e

        ffmpeg(["-i", str(raw), "-ar", str(self.cfg.sample_rate), "-ac", "1",
                "-c:a", "pcm_s16le", str(output_path)],
               stage="tts", what="espeak resample")
        raw.unlink(missing_ok=True)
        self._validate(output_path, text, self.name, voice_id)
        return TTSResult(path=output_path, duration_s=self._measure(output_path),
                         engine=self.name, voice_id=voice_id, pace=pace,
                         characters=len(text))


# ═══════════════════════════════════════════════════════════ factory ════════

def _construct(provider: str, cfg: TTSConfig, secrets: Secrets) -> TTSEngine:
    if provider == "vieneu":
        from app.tts.vieneu import VieNeuTTS
        engine = VieNeuTTS(cfg, secrets)
        engine._load()              # fail fast, before any segment is queued
        return engine
    if provider == "gemini":
        from app.tts.gemini import GeminiTTS
        engine = GeminiTTS(cfg, secrets)
        engine._resolve_model()     # fail fast on a bad key or missing model
        return engine
    if provider == "google":
        return GoogleTTS(cfg, secrets)
    if provider == "elevenlabs":
        return ElevenLabsTTS(cfg, secrets)
    if provider == "espeak":
        return EspeakTTS(cfg)
    raise EngineUnavailableError(
        f"unknown TTS provider: {provider}", stage="tts",
        action="Valid providers: vieneu, gemini, google, elevenlabs, espeak")


def build_tts(cfg: TTSConfig, secrets: Secrets) -> TTSEngine:
    """Build the configured engine, degrading through the fallback chain.

    The chain always ends at espeak, which has no dependencies beyond the
    binary, so a run never dies for lack of a voice — but it warns loudly,
    because espeak is not an output-quality voice.
    """
    log = get_logger()
    order: list[str] = [cfg.provider]
    if cfg.fallback != "none" and cfg.fallback not in order:
        order.append(cfg.fallback)
    if "espeak" not in order:
        order.append("espeak")

    last: Exception | None = None
    for provider in order:
        try:
            engine = _construct(provider, cfg, secrets)
        except EngineUnavailableError as e:
            log.warn("tts", f"{provider} unavailable: {e.cause}")
            last = e
            continue
        if provider != cfg.provider:
            log.warn("tts", f"falling back to TTS provider: {provider}")
        return engine
    raise last or EngineUnavailableError(
        f"no TTS engine available (tried {order})", stage="tts",
        action="Configure credentials, or install espeak-ng for offline output.")
