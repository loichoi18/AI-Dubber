"""faster-whisper ASR — the production engine.

large-v3 at int8_float16 is roughly 2.9 GB of VRAM, which fits a 6 GB card with
headroom for CUDA context. The model is loaded inside a context manager so its
VRAM is released before alignment and diarization load their own models.
"""
from __future__ import annotations

from pathlib import Path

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
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise EngineUnavailableError(
                "faster-whisper is not installed",
                stage="asr", component="faster_whisper",
                action=("pip install faster-whisper. For GPU you also need "
                        "CUDA 12 with cuDNN 9. To transcribe without a model, "
                        "use --transcript to supply an existing SRT/VTT."),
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

            segments_iter, info = model.transcribe(
                str(audio_path),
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
