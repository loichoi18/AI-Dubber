"""Forced alignment — word-level timestamps.

Whisper's own word timestamps come from cross-attention DTW and drift. Dubbing
needs precise boundaries because those boundaries become the time budget for
the Vietnamese line, so wav2vec2 forced alignment (aligning a known transcript
against the audio) is used instead: a strictly easier and more accurate problem.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from app.asr.base import ASRResult
from app.config.settings import AlignmentConfig
from app.core.errors import EngineUnavailableError
from app.core.logging import get_logger
from app.core.models import Word
from app.utils.gpu import release, resolve_device


class AlignmentEngine(ABC):
    name = "base"

    @abstractmethod
    def align(self, asr: ASRResult, audio_path: Path) -> ASRResult:
        ...


class WhisperXAligner(AlignmentEngine):
    name = "whisperx"

    def __init__(self, cfg: AlignmentConfig) -> None:
        self.cfg = cfg

    def align(self, asr: ASRResult, audio_path: Path) -> ASRResult:
        try:
            import whisperx
        except ImportError as e:
            raise EngineUnavailableError(
                "whisperx is not installed",
                stage="alignment", component="whisperx",
                action=("pip install whisperx, or set alignment.enabled: false "
                        "to fall back to proportional word timing."),
            ) from e

        log = get_logger()
        device = resolve_device(self.cfg.device, need_gb=1.5, stage="alignment")
        model = meta = None
        try:
            model, meta = whisperx.load_align_model(
                language_code=asr.language, device=device,
                model_name=self.cfg.model,
            )
            payload = [{"start": s.start, "end": s.end, "text": s.text}
                       for s in asr.segments]
            audio = whisperx.load_audio(str(audio_path))
            result = whisperx.align(payload, model, meta, audio, device,
                                    return_char_alignments=False)

            aligned = result.get("segments", [])
            unaligned = 0
            for seg, out in zip(asr.segments, aligned):
                words: list[Word] = []
                for w in out.get("words", []) or []:
                    start, end = w.get("start"), w.get("end")
                    if start is None or end is None:
                        unaligned += 1      # e.g. "2014." or "£13.60"
                    words.append(Word(text=str(w.get("word", "")).strip(),
                                      start=start, end=end,
                                      score=w.get("score")))
                if words:
                    seg.words = words
                    # Tighten segment bounds to the actual first/last word.
                    firsts = [w.start for w in words if w.start is not None]
                    lasts = [w.end for w in words if w.end is not None]
                    if firsts and lasts:
                        seg.start, seg.end = min(firsts), max(lasts)
            if unaligned:
                log.warn("alignment", f"{unaligned} words could not be aligned "
                                      f"(numerals/symbols) — timestamps left null")
            log.info("alignment", f"word-aligned {len(aligned)} segments "
                                  f"on {device}")
            return asr
        except EngineUnavailableError:
            raise
        except Exception as e:
            raise EngineUnavailableError(
                f"alignment failed: {e}",
                stage="alignment", component="whisperx",
                action=("The wav2vec2 alignment model downloads on first use. "
                        "Set alignment.enabled: false to skip it."),
            ) from e
        finally:
            del model, meta
            release()


class ProportionalAligner(AlignmentEngine):
    """Fallback: distribute word timings across the segment by character count.

    Deliberately crude, and it is NOT forced alignment — it is only good enough
    to give the segment-splitting logic candidate boundaries. Any output that
    depends on it is flagged.
    """
    name = "proportional"

    def align(self, asr: ASRResult, audio_path: Path) -> ASRResult:
        for seg in asr.segments:
            if seg.words:
                continue
            tokens = seg.text.split()
            if not tokens:
                continue
            weights = [len(t) + 1 for t in tokens]
            total = sum(weights)
            span = max(seg.duration, 1e-3)
            t = seg.start
            words: list[Word] = []
            for tok, w in zip(tokens, weights):
                dur = span * (w / total)
                words.append(Word(text=tok, start=round(t, 3),
                                  end=round(t + dur, 3), score=None))
                t += dur
            seg.words = words
        return asr


def build_aligner(cfg: AlignmentConfig) -> AlignmentEngine | None:
    if not cfg.enabled or cfg.engine == "none":
        return None
    return WhisperXAligner(cfg)
