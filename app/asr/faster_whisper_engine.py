"""faster-whisper ASR — the production engine.

large-v3 at int8_float16 is roughly 2.9 GB of VRAM, which fits a 6 GB card with
headroom for CUDA context. The model is loaded inside a context manager so its
VRAM is released before alignment and diarization load their own models.
"""
from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np

from app.asr.base import ASREngine, ASRResult, ASRSegment
from app.config.settings import ASRConfig
from app.core.errors import ASRError, EngineUnavailableError
from app.core.logging import get_logger
from app.core.models import Word
from app.utils.gpu import release, resolve_device

# Approximate VRAM needs, used to decide whether CUDA is viable.
VRAM_BY_COMPUTE = {
    "float16": 4.6, "int8_float16": 3.0, "int8": 2.6, "float32": 9.0,
}


WHISPER_RATE = 16000


def _stub_pyav() -> None:
    """Stand in for PyAV when its DLLs cannot load.

    faster-whisper imports `av` at package import, but only uses it to decode
    file paths. Windows Smart App Control can block PyAV's bundled FFmpeg DLLs
    ("An Application Control policy has blocked this file"). Since this engine
    always passes decoded samples, a placeholder module is enough; touching it
    raises a clear error instead of a DLL failure.
    """
    stub = types.ModuleType("av")
    # A real spec, so importlib.util.find_spec("av") (used by transformers)
    # does not raise "av.__spec__ is None".
    stub.__spec__ = importlib.machinery.ModuleSpec("av", loader=None)

    def _blocked(name: str):
        raise ImportError(
            f"PyAV is unavailable (av.{name}); pass decoded audio, not a path")

    stub.__getattr__ = _blocked  # type: ignore[attr-defined]
    for mod in [m for m in sys.modules if m == "av" or m.startswith("av.")
                or m == "faster_whisper" or m.startswith("faster_whisper.")]:
        del sys.modules[mod]
    sys.modules["av"] = stub


def _import_whisper_model():
    try:
        from faster_whisper import WhisperModel
        return WhisperModel
    except ImportError as e:
        msg = str(e)
        av_failed = (getattr(e, "name", "") or "").startswith("av") or \
            "DLL load failed" in msg or "Application Control" in msg
        if not av_failed:
            raise
        get_logger().warn(
            "asr", "PyAV could not load (blocked DLL?) - decoding audio with "
                   "soundfile instead")
        _stub_pyav()
        from faster_whisper import WhisperModel
        return WhisperModel


def _load_16k_mono(path: Path) -> np.ndarray:
    """Decode to the 16 kHz mono float32 array Whisper expects."""
    from app.audio.io import read
    data, sr = read(path, mono=True, dtype="float32")
    if sr != WHISPER_RATE:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(int(sr), WHISPER_RATE)
        data = resample_poly(data, WHISPER_RATE // g, int(sr) // g)
    return np.ascontiguousarray(data, dtype=np.float32)


class FasterWhisperASR(ASREngine):
    name = "faster_whisper"

    def __init__(self, cfg: ASRConfig) -> None:
        self.cfg = cfg

    def _device(self) -> tuple[str, str]:
        need = VRAM_BY_COMPUTE.get(self.cfg.compute_type, 3.0)
        device = resolve_device(self.cfg.device, need_gb=need, stage="asr")
        compute = self.cfg.compute_type
        if device == "cpu" and compute in ("float16", "int8_float16"):
            # float16 is a GPU format; on CPU it silently degrades or errors.
            compute = "int8"
        return device, compute

    def transcribe(self, audio_path: Path) -> ASRResult:
        try:
            WhisperModel = _import_whisper_model()
        except ImportError as e:
            raise EngineUnavailableError(
                f"faster-whisper could not be imported: {e}",
                stage="asr", component="faster_whisper",
                action=("pip install faster-whisper. If the cause mentions "
                        "pkg_resources: pip install \"setuptools<81\". For GPU "
                        "you also need CUDA 12 with cuDNN 9. To transcribe "
                        "without a model, use --transcript with an SRT/VTT."),
            ) from e

        log = get_logger()
        device, compute = self._device()
        log.info("asr", f"faster-whisper {self.cfg.model} on {device} ({compute})")

        model = None
        try:
            try:
                model = WhisperModel(self.cfg.model, device=device,
                                     compute_type=compute)
            except Exception as e:
                raise EngineUnavailableError(
                    f"could not load Whisper model '{self.cfg.model}': {e}",
                    stage="asr", component="faster_whisper",
                    action=("The model downloads from Hugging Face on first "
                            "use — check network access and disk space. "
                            "Run `python scripts/download_models.py` first."),
                ) from e

            # Decoded here rather than by faster-whisper, so PyAV is never needed.
            audio = _load_16k_mono(audio_path)
            segments_iter, info = model.transcribe(
                audio,
                language=self.cfg.language or None,
                beam_size=self.cfg.beam_size,
                word_timestamps=self.cfg.word_timestamps,
                vad_filter=self.cfg.vad_filter,
                condition_on_previous_text=self.cfg.condition_on_previous_text,
            )

            segments: list[ASRSegment] = []
            for i, s in enumerate(segments_iter, start=1):
                words = [
                    Word(text=w.word.strip(), start=w.start, end=w.end,
                         score=getattr(w, "probability", None))
                    for w in (s.words or [])
                ] if self.cfg.word_timestamps else []
                segments.append(ASRSegment(
                    id=i, start=float(s.start), end=float(s.end),
                    text=(s.text or "").strip(), words=words,
                    confidence=_logprob_to_conf(getattr(s, "avg_logprob", None)),
                    no_speech_prob=getattr(s, "no_speech_prob", None),
                ))
                if i % 25 == 0:
                    log.info("asr", f"transcribed {i} segments "
                                    f"({s.end:.0f}s of audio)")

            if not segments:
                raise ASRError(
                    "no speech was transcribed",
                    stage="asr", component="faster_whisper",
                    input_ref=str(audio_path),
                    action=("The audio may be silent, music-only, or not "
                            "English. Check with `python -m app inspect`."),
                )

            return ASRResult(
                engine=self.name, model=self.cfg.model,
                language=info.language or self.cfg.language,
                language_probability=getattr(info, "language_probability", None),
                duration_s=float(getattr(info, "duration", 0.0)),
                segments=segments, device=device,
            )
        finally:
            del model
            release()


def _logprob_to_conf(avg_logprob: float | None) -> float | None:
    """Map Whisper's average log-probability onto a 0-1 confidence."""
    if avg_logprob is None:
        return None
    import math
    return round(min(1.0, math.exp(avg_logprob)), 4)
