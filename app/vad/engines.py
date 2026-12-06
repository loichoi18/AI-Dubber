"""VAD engines: Silero (primary), WebRTC (fallback), energy (last resort).

All three are real detectors. The energy engine is deliberately simple and is
labelled as low quality wherever its output is used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.audio.io import read
from app.config.settings import VADConfig
from app.core.errors import EngineUnavailableError
from app.core.logging import get_logger
from app.vad.base import SpeechRegion, VADEngine, VADResult

SILERO_REPO = "snakers4/silero-vad:v6.3"


class SileroVAD(VADEngine):
    """Silero VAD v5 — MIT, ~2 MB, sub-millisecond per 30 ms chunk on CPU.

    Loaded through torch.hub (needs network on first use) or from a local
    snapshot if one has been vendored.
    """
    name = "silero"

    def __init__(self, cfg: VADConfig) -> None:
        self.cfg = cfg
        self._model = None
        self._utils = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
        except ImportError as e:
            raise EngineUnavailableError(
                "PyTorch is required for Silero VAD",
                stage="vad", component="silero",
                action="pip install torch, or set vad.engine: webrtc",
            ) from e
        try:
            self._model, self._utils = torch.hub.load(
                # Pinned to a release tag: torch.hub runs the repo's hubconf.py,
                # so tracking `master` would execute whatever lands there next.
                repo_or_dir=SILERO_REPO, model="silero_vad",
                force_reload=False, onnx=True, trust_repo=True,
            )
        except Exception as e:
            raise EngineUnavailableError(
                f"could not load Silero VAD: {e}",
                stage="vad", component="silero",
                action=("Silero downloads from GitHub on first use — check "
                        "network access, or set vad.engine: webrtc to use the "
                        "offline fallback."),
            ) from e

    def detect(self, audio_path: Path) -> VADResult:
        self._load()
        import torch
        get_speech_timestamps = self._utils[0]
        wav, sr = read(audio_path, mono=True)
        if sr not in (8000, 16000):
            raise EngineUnavailableError(
                f"Silero VAD supports 8 kHz and 16 kHz only (got {sr})",
                stage="vad", component="silero",
                action="Feed it the 16 kHz analysis track.",
            )
        stamps = get_speech_timestamps(
            torch.from_numpy(wav), self._model,
            sampling_rate=sr,
            threshold=self.cfg.threshold,
            min_speech_duration_ms=self.cfg.min_speech_ms,
            min_silence_duration_ms=self.cfg.min_silence_ms,
            speech_pad_ms=self.cfg.speech_pad_ms,
        )
        total = len(wav) / sr
        regions = [SpeechRegion(start=s["start"] / sr, end=s["end"] / sr)
                   for s in stamps]
        return _result(self.name, regions, total)


class WebRTCVAD(VADEngine):
    """WebRTC VAD — BSD, GMM/energy based. Fast, offline, weaker in noise."""
    name = "webrtc"

    FRAME_MS = 30

    def __init__(self, cfg: VADConfig) -> None:
        self.cfg = cfg

    def detect(self, audio_path: Path) -> VADResult:
        try:
            import webrtcvad
        except ImportError as e:
            raise EngineUnavailableError(
                "webrtcvad is not installed",
                stage="vad", component="webrtc",
                action="pip install webrtcvad-wheels, or set vad.engine: energy",
            ) from e

        wav, sr = read(audio_path, mono=True)
        if sr not in (8000, 16000, 32000, 48000):
            raise EngineUnavailableError(
                f"WebRTC VAD needs 8/16/32/48 kHz (got {sr})",
                stage="vad", component="webrtc",
                action="Feed it the 16 kHz analysis track.")

        vad = webrtcvad.Vad(self.cfg.webrtc_aggressiveness)
        pcm = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
        frame_len = int(sr * self.FRAME_MS / 1000)
        raw: list[SpeechRegion] = []
        cur_start: float | None = None

        for i in range(0, len(pcm) - frame_len + 1, frame_len):
            frame = pcm[i:i + frame_len].tobytes()
            t = i / sr
            try:
                voiced = vad.is_speech(frame, sr)
            except Exception:
                voiced = False
            if voiced and cur_start is None:
                cur_start = t
            elif not voiced and cur_start is not None:
                raw.append(SpeechRegion(start=cur_start, end=t))
                cur_start = None
        total = len(pcm) / sr
        if cur_start is not None:
            raw.append(SpeechRegion(start=cur_start, end=total))

        regions = self.merge(raw, self.cfg.min_silence_ms / 1000,
                             self.cfg.min_speech_ms / 1000,
                             self.cfg.speech_pad_ms / 1000, total)
        return _result(self.name, regions, total)


class EnergyVAD(VADEngine):
    """Adaptive energy + zero-crossing VAD. No dependencies at all.

    Genuinely detects speech-like activity, but it is the weakest option and
    output derived from it is flagged accordingly.
    """
    name = "energy"

    FRAME_MS = 30

    def __init__(self, cfg: VADConfig) -> None:
        self.cfg = cfg

    def detect(self, audio_path: Path) -> VADResult:
        wav, sr = read(audio_path, mono=True)
        total = len(wav) / sr
        n = int(sr * self.FRAME_MS / 1000)
        if n <= 0 or len(wav) < n:
            return _result(self.name, [], total)

        frames = wav[:len(wav) // n * n].reshape(-1, n)
        energy = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)

        # Adaptive floor: noise is estimated from the quietest 10% of frames,
        # so the threshold follows the recording rather than a fixed constant.
        noise = np.percentile(energy, 10)
        speech = np.percentile(energy, 90)
        thresh = noise + (speech - noise) * 0.22
        voiced = (energy > thresh) & (zcr < 0.55)

        raw: list[SpeechRegion] = []
        start: float | None = None
        for i, v in enumerate(voiced):
            t = i * n / sr
            if v and start is None:
                start = t
            elif not v and start is not None:
                raw.append(SpeechRegion(start=start, end=t))
                start = None
        if start is not None:
            raw.append(SpeechRegion(start=start, end=total))

        regions = self.merge(raw, self.cfg.min_silence_ms / 1000,
                             self.cfg.min_speech_ms / 1000,
                             self.cfg.speech_pad_ms / 1000, total)
        return _result(self.name, regions, total)


def _result(engine: str, regions: list[SpeechRegion], total: float) -> VADResult:
    return VADResult(
        engine=engine, regions=regions,
        total_speech_s=sum(r.duration for r in regions),
        total_duration_s=total,
    )


_REGISTRY: dict[str, type[VADEngine]] = {
    "silero": SileroVAD, "webrtc": WebRTCVAD, "energy": EnergyVAD,
}


def build_vad(cfg: VADConfig) -> VADEngine:
    """Build the configured VAD, degrading through the fallback chain."""
    log = get_logger()
    order = [cfg.engine]
    if cfg.fallback != "none" and cfg.fallback != cfg.engine:
        order.append(cfg.fallback)
    if "energy" not in order:
        order.append("energy")          # always terminates: energy has no deps

    last: Exception | None = None
    for name in order:
        cls = _REGISTRY.get(name)
        if cls is None:
            continue
        engine = cls(cfg)
        if name == "silero":
            try:
                engine._load()          # fail fast, before audio is read
            except EngineUnavailableError as e:
                log.warn("vad", f"silero unavailable ({e.cause}) — trying next")
                last = e
                continue
        if name != cfg.engine:
            log.warn("vad", f"using fallback VAD engine: {name}")
        return engine
    raise last or EngineUnavailableError("no VAD engine available", stage="vad")
