"""Gemini TTS — free-tier Vietnamese synthesis using the Gemini Developer API.

Why this engine exists: it needs only a GEMINI_API_KEY from AI Studio — no
Google Cloud project, no service account, no billing account — and the Flash TTS
models are free of charge on the Developer API free tier. That makes it the
zero-cost path to a real Vietnamese dub, as opposed to Cloud TTS (Chirp 3 HD),
which is cheap and has a generous free quota but still requires billing on file.

Two honest limitations:

  * No numeric rate parameter. Chirp 3 HD exposes `speaking_rate`, which is the
    cheapest timing lever available. Gemini is promptable but not precisely
    controllable, so `supports_pace` is False and the fitter reaches for the
    LLM-rewrite and time-stretch levers instead. Prompt-steering the rate would
    make durations unpredictable, which is worse for isochrony than a clean
    stretch.
  * Voice gender is not published. The docs describe voices by style ("Bright",
    "Firm"), not gender, so the labels below are best-effort and exist only to
    help assign *distinct* voices per speaker. Override them in
    configs/voices_vi.yaml if a voice sounds wrong.

Audio comes back as raw PCM (24 kHz, 16-bit, mono, little-endian), not a
container, so it is wrapped into a WAV before returning.
"""
from __future__ import annotations

import struct
import wave
from pathlib import Path

from app.config.settings import Secrets, TTSConfig
from app.core.errors import EngineUnavailableError, TTSError
from app.core.logging import get_logger
from app.core.models import Gender
from app.tts.base import TTSEngine, TTSResult, Voice
from app.utils.retry import with_retry

# Gemini returns raw little-endian 16-bit PCM at 24 kHz, mono.
PCM_RATE = 24000
PCM_WIDTH = 2
PCM_CHANNELS = 1

# Model ids move between releases, so the engine probes for a working TTS model
# rather than hardcoding one. Ordered cheapest/most-available first; every entry
# here is a Flash-class model, which is what the free tier covers.
MODEL_CANDIDATES = (
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
)

# The 30 prebuilt voices. Gender labels are BEST-EFFORT — see module docstring.
PREBUILT_VOICES: tuple[tuple[str, Gender, str], ...] = (
    ("Zephyr",         Gender.FEMALE, "high"),
    ("Kore",           Gender.FEMALE, "mid"),
    ("Aoede",          Gender.FEMALE, "high"),
    ("Leda",           Gender.FEMALE, "low"),
    ("Callirrhoe",     Gender.FEMALE, "mid"),
    ("Autonoe",        Gender.FEMALE, "high"),
    ("Despina",        Gender.FEMALE, "mid"),
    ("Erinome",        Gender.FEMALE, "low"),
    ("Laomedeia",      Gender.FEMALE, "high"),
    ("Achernar",       Gender.FEMALE, "mid"),
    ("Gacrux",         Gender.FEMALE, "low"),
    ("Pulcherrima",    Gender.FEMALE, "mid"),
    ("Vindemiatrix",   Gender.FEMALE, "low"),
    ("Sulafat",        Gender.FEMALE, "mid"),
    ("Puck",           Gender.MALE,   "mid"),
    ("Charon",         Gender.MALE,   "low"),
    ("Fenrir",         Gender.MALE,   "high"),
    ("Orus",           Gender.MALE,   "mid"),
    ("Enceladus",      Gender.MALE,   "low"),
    ("Iapetus",        Gender.MALE,   "mid"),
    ("Umbriel",        Gender.MALE,   "low"),
    ("Algieba",        Gender.MALE,   "mid"),
    ("Algenib",        Gender.MALE,   "low"),
    ("Rasalgethi",     Gender.MALE,   "mid"),
    ("Alnilam",        Gender.MALE,   "high"),
    ("Schedar",        Gender.MALE,   "mid"),
    ("Achird",         Gender.MALE,   "high"),
    ("Zubenelgenubi",  Gender.MALE,   "low"),
    ("Sadachbia",      Gender.MALE,   "mid"),
    ("Sadaltager",     Gender.MALE,   "mid"),
)


class GeminiTTS(TTSEngine):
    name = "gemini"
    supports_pace = False            # no numeric rate parameter — see docstring
    native_sample_rate = PCM_RATE

    def __init__(self, cfg: TTSConfig, secrets: Secrets) -> None:
        self.cfg = cfg
        try:
            from google import genai
        except ImportError as e:
            raise EngineUnavailableError(
                "google-genai is not installed",
                stage="tts", component="gemini",
                action="pip install google-genai",
            ) from e
        key = secrets.get("gemini")
        if not key:
            raise EngineUnavailableError(
                "GEMINI_API_KEY is not set",
                stage="tts", component="gemini",
                action=("Get a free key at https://aistudio.google.com/apikey "
                        "(no billing account needed) and set GEMINI_API_KEY in "
                        ".env or as an environment variable."),
            )
        self._genai = genai
        self._client = genai.Client(api_key=key)
        self._model: str | None = cfg.gemini_tts_model or None

    # ── model discovery ──
    def _resolve_model(self) -> str:
        """Pick a TTS model this key can actually reach.

        Model ids change between releases; probing the live list beats
        hardcoding one and failing with an opaque 404 months later.
        """
        if self._model:
            return self._model
        log = get_logger()
        try:
            available = {m.name.replace("models/", "") for m in self._client.models.list()}
        except Exception as e:
            raise EngineUnavailableError(
                f"could not list Gemini models: {e}",
                stage="tts", component="gemini",
                action="Check GEMINI_API_KEY is valid and you have network access.",
            ) from e

        for candidate in MODEL_CANDIDATES:
            if candidate in available:
                self._model = candidate
                log.info("tts", f"Gemini TTS model: {candidate}")
                return candidate

        # Fall back to any model whose id looks like a TTS model.
        tts_like = sorted(n for n in available if "tts" in n.lower())
        if tts_like:
            self._model = tts_like[0]
            log.warn("tts", f"none of the known TTS models were available; "
                            f"using {self._model}")
            return self._model

        raise EngineUnavailableError(
            "no text-to-speech model is available to this API key",
            stage="tts", component="gemini",
            context={"models seen": len(available)},
            action=("TTS may not be enabled for your key or region. Use "
                    "--tts vieneu for a fully local alternative, or --tts google "
                    "with Cloud TTS credentials."),
        )

    def list_voices(self) -> list[Voice]:
        return [Voice(id=name, gender=gender, pitch_band=band,
                      label=f"Gemini {name}")
                for name, gender, band in PREBUILT_VOICES]

    # ── synthesis ──
    def generate(self, text: str, voice_id: str, output_path: Path,
                 *, pace: float = 1.0, pitch: float = 0.0) -> TTSResult:
        if not text or not text.strip():
            raise TTSError("cannot synthesise empty text", stage="tts",
                           component="gemini",
                           action="Check the translation stage produced text.")
        model = self._resolve_model()
        types = self._genai.types

        # Steering the model to read the line verbatim matters: without it the
        # model sometimes answers the text instead of speaking it.
        prompt = f"Read this Vietnamese line aloud, naturally and verbatim:\n{text}"

        def call() -> bytes:
            resp = self._client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=voice_id,
                            )
                        )
                    ),
                ),
            )
            return _extract_pcm(resp)

        try:
            pcm = with_retry(call, attempts=self.cfg.max_retries,
                             base_delay=2.0, stage="tts",
                             what=f"Gemini synth ({voice_id})")
        except Exception as e:
            raise TTSError(
                f"Gemini TTS synthesis failed: {e}",
                stage="tts", component="gemini",
                context={"voice": voice_id, "model": model, "text": text[:60]},
                action=("Free-tier keys are rate limited — if this is a long "
                        "video, lower tts.concurrency or switch to "
                        "--tts vieneu, which runs locally with no limits."),
            ) from e

        _write_wav(output_path, pcm)
        self._validate(output_path, text, self.name, voice_id)

        # No native rate control, so honour `pace` with a post-hoc stretch. The
        # fitter normally handles stretching itself; this keeps the engine
        # contract intact for any caller that passes pace anyway.
        if abs(pace - 1.0) > 1e-3:
            from app.audio.timestretch import time_stretch
            tmp = output_path.with_name(output_path.stem + "_paced.wav")
            time_stretch(output_path, tmp, pace)
            tmp.replace(output_path)

        return TTSResult(path=output_path,
                         duration_s=self._measure(output_path),
                         engine=self.name, voice_id=voice_id, pace=pace,
                         characters=len(text))


# ── helpers ─────────────────────────────────────────────────────────────────

def _extract_pcm(resp) -> bytes:
    """Pull the audio bytes out of a generate_content response."""
    candidates = getattr(resp, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        for part in (getattr(content, "parts", None) or []):
            blob = getattr(part, "inline_data", None)
            data = getattr(blob, "data", None) if blob else None
            if data:
                return data
    # A text part instead of audio usually means the model refused or answered
    # the prompt rather than reading it.
    text = getattr(resp, "text", None)
    raise RuntimeError(
        f"response contained no audio{f' (got text: {text[:120]!r})' if text else ''}"
    )


def _write_wav(path: Path, pcm: bytes) -> Path:
    """Wrap raw PCM in a WAV container so the rest of the pipeline can read it."""
    if len(pcm) < 64:
        raise TTSError("Gemini returned an empty audio payload",
                       stage="tts", component="gemini")
    # Some responses already carry a RIFF header; do not double-wrap.
    if pcm[:4] == b"RIFF":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pcm)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(PCM_CHANNELS)
        wf.setsampwidth(PCM_WIDTH)
        wf.setframerate(PCM_RATE)
        wf.writeframes(pcm)
    return path


def pcm_duration(pcm: bytes) -> float:
    """Duration of a raw PCM buffer, for tests and sanity checks."""
    return len(pcm) / (PCM_RATE * PCM_WIDTH * PCM_CHANNELS)


assert struct.calcsize("<h") == PCM_WIDTH  # guards the PCM assumptions above
