"""Diarization engines.

pyannote 3.1 is the production choice (MIT weights, overlap-aware). Its
published DER on AVA-AVD — movie and TV audio — is 50%, so speaker attribution
on hard cinematic content will be visibly wrong. The architecture compensates by
flagging low confidence and by making the voice map human-editable; it does not
pretend the problem is solved.

The spectral fallback is a genuine MFCC + agglomerative clustering diarizer. It
is materially weaker than pyannote and everything derived from it is marked
quality="low".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.audio.io import read
from app.config.settings import DiarizationConfig, VADConfig
from app.core.errors import DiarizationError, EngineUnavailableError
from app.core.logging import get_logger
from app.diarization.base import DiarizationEngine, DiarizationResult, SpeakerTurn
from app.utils.gpu import release, resolve_device


class PyannoteDiarizer(DiarizationEngine):
    name = "pyannote"

    def __init__(self, cfg: DiarizationConfig, hf_token: str | None) -> None:
        self.cfg = cfg
        self.hf_token = hf_token

    def diarize(self, audio_path: Path) -> DiarizationResult:
        try:
            from pyannote.audio import Pipeline
        except ImportError as e:
            raise EngineUnavailableError(
                "pyannote.audio is not installed",
                stage="diarization", component="pyannote",
                action=("pip install pyannote.audio, or set "
                        "diarization.engine: spectral for the offline fallback."),
            ) from e

        if not self.hf_token:
            raise EngineUnavailableError(
                "pyannote requires a Hugging Face token",
                stage="diarization", component="pyannote",
                action=("1) Accept the conditions at "
                        "https://huggingface.co/pyannote/speaker-diarization-3.1 "
                        "and https://huggingface.co/pyannote/segmentation-3.0  "
                        "2) Set HF_TOKEN in your .env  "
                        "3) Or set diarization.engine: spectral"),
            )

        log = get_logger()
        device = resolve_device(self.cfg.device, need_gb=2.5, stage="diarization")
        pipeline = None
        try:
            try:
                pipeline = Pipeline.from_pretrained(self.cfg.model,
                                                    use_auth_token=self.hf_token)
            except Exception as e:
                raise EngineUnavailableError(
                    f"could not load {self.cfg.model}: {e}",
                    stage="diarization", component="pyannote",
                    action=("Most often this means the model conditions have "
                            "not been accepted on Hugging Face, or the token "
                            "is wrong. See the model page."),
                ) from e

            if device == "cuda":
                import torch
                pipeline.to(torch.device("cuda"))

            kwargs: dict = {}
            if self.cfg.min_speakers:
                kwargs["min_speakers"] = self.cfg.min_speakers
            if self.cfg.max_speakers:
                kwargs["max_speakers"] = self.cfg.max_speakers
            if kwargs:
                log.info("diarization", f"speaker count hints: {kwargs}")

            annotation = pipeline(str(audio_path), **kwargs)

            turns = [
                SpeakerTurn(speaker=spk, start=float(seg.start),
                            end=float(seg.end), confidence=1.0)
                for seg, _, spk in annotation.itertracks(yield_label=True)
            ]
            speakers = sorted({t.speaker for t in turns})
            result = DiarizationResult(
                engine=self.name, turns=turns, num_speakers=len(speakers),
                overlap_regions=_find_overlaps(turns), quality="high",
            )
            log.info("diarization", f"{len(speakers)} speakers, {len(turns)} turns, "
                                    f"{len(result.overlap_regions)} overlap regions")
            return result
        finally:
            del pipeline
            release()


class SpectralDiarizer(DiarizationEngine):
    """Offline fallback: MFCC-like features + agglomerative clustering.

    Real algorithm, meaningfully weaker than pyannote. Works with no model
    download and no token, which makes it the degradation path rather than a
    hard failure.
    """
    name = "spectral"

    N_MELS = 26
    N_MFCC = 13
    FRAME_MS = 25
    HOP_MS = 10

    def __init__(self, cfg: DiarizationConfig) -> None:
        self.cfg = cfg

    def diarize(self, audio_path: Path) -> DiarizationResult:
        log = get_logger()
        log.warn("diarization", "using spectral fallback — materially less "
                                "accurate than pyannote; segments will be "
                                "flagged low-confidence")

        from app.vad.engines import build_vad
        vad = build_vad(VADConfig(engine="webrtc", fallback="energy"))
        regions = vad.detect(audio_path).regions
        if not regions:
            raise DiarizationError(
                "no speech regions found to cluster",
                stage="diarization", component="spectral",
                action="The audio may be silent or music-only.")

        wav, sr = read(audio_path, mono=True)

        feats: list[np.ndarray] = []
        kept: list = []
        for r in regions:
            a, b = int(r.start * sr), int(r.end * sr)
            chunk = wav[a:b]
            if len(chunk) < sr * 0.35:      # too short to characterise a voice
                continue
            feats.append(self._embed(chunk, sr))
            kept.append(r)

        if not feats:
            raise DiarizationError(
                "no speech region was long enough to characterise",
                stage="diarization", component="spectral",
                action="Try pyannote, or accept single-speaker output.")

        X = np.vstack(feats)
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        labels = self._cluster(X)

        turns = [SpeakerTurn(speaker=f"SPEAKER_{lab:02d}", start=r.start,
                             end=r.end, confidence=0.45)
                 for r, lab in zip(kept, labels)]
        turns = _merge_adjacent(turns)
        n = len({t.speaker for t in turns})
        log.info("diarization", f"spectral clustering found {n} speaker(s) "
                                f"across {len(turns)} turns")
        return DiarizationResult(engine=self.name, turns=turns, num_speakers=n,
                                 overlap_regions=[], quality="low")

    # ── features ──
    def _embed(self, chunk: np.ndarray, sr: int) -> np.ndarray:
        """Mean+std of MFCCs plus log-F0 — a compact voice signature."""
        mfcc = self._mfcc(chunk, sr)
        f0 = _estimate_f0(chunk, sr)
        return np.concatenate([
            mfcc.mean(axis=0), mfcc.std(axis=0),
            [np.log(f0 + 1.0)],
        ])[None, :]

    def _mfcc(self, x: np.ndarray, sr: int) -> np.ndarray:
        from scipy.fftpack import dct
        n_fft = 1 << int(np.ceil(np.log2(sr * self.FRAME_MS / 1000)))
        hop = int(sr * self.HOP_MS / 1000)
        if len(x) < n_fft:
            x = np.pad(x, (0, n_fft - len(x)))
        window = np.hanning(n_fft)
        frames = [x[i:i + n_fft] * window
                  for i in range(0, len(x) - n_fft + 1, hop)]
        if not frames:
            frames = [x[:n_fft] * window]
        spec = np.abs(np.fft.rfft(np.array(frames), axis=1)) ** 2
        fb = _mel_filterbank(self.N_MELS, n_fft, sr)
        mel = np.maximum(spec @ fb.T, 1e-10)
        return dct(np.log(mel), type=2, axis=1, norm="ortho")[:, 1:self.N_MFCC + 1]

    def _cluster(self, X: np.ndarray) -> np.ndarray:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import pdist

        n = X.shape[0]
        if n < 2:
            return np.zeros(n, dtype=int)
        Z = linkage(pdist(X, metric="cosine"), method="average")

        lo = self.cfg.min_speakers or 1
        hi = self.cfg.max_speakers or min(6, max(2, n // 3))
        if self.cfg.min_speakers and self.cfg.min_speakers == self.cfg.max_speakers:
            return fcluster(Z, t=self.cfg.min_speakers, criterion="maxclust") - 1

        # Choose k by silhouette score across the allowed range.
        best_k, best_score = 1, -1.0
        for k in range(max(1, lo), max(2, hi) + 1):
            if k >= n:
                break
            labels = fcluster(Z, t=k, criterion="maxclust")
            if len(set(labels)) < 2:
                continue
            score = _silhouette(X, labels)
            if score > best_score:
                best_k, best_score = k, score
        if best_k == 1:
            return np.zeros(n, dtype=int)
        return fcluster(Z, t=best_k, criterion="maxclust") - 1


# ── helpers ─────────────────────────────────────────────────────────────────

def _mel_filterbank(n_mels: int, n_fft: int, sr: int) -> np.ndarray:
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10 ** (m / 2595.0) - 1.0)
    lo, hi = hz2mel(60.0), hz2mel(sr / 2)
    points = mel2hz(np.linspace(lo, hi, n_mels + 2))
    bins = np.floor((n_fft + 1) * points / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        if c > l:
            fb[m - 1, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[m - 1, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


def _estimate_f0(x: np.ndarray, sr: int, fmin: float = 60.0,
                 fmax: float = 400.0) -> float:
    """Autocorrelation pitch estimate — also used for gender inference."""
    if len(x) < sr // 20:
        return 0.0
    x = x - x.mean()
    corr = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo, hi = int(sr / fmax), min(int(sr / fmin), len(corr) - 1)
    if hi <= lo:
        return 0.0
    peak = int(np.argmax(corr[lo:hi])) + lo
    if corr[0] <= 0 or corr[peak] / corr[0] < 0.25:
        return 0.0                    # unvoiced
    return float(sr / peak)


def _silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    from scipy.spatial.distance import cdist
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return -1.0
    D = cdist(X, X, metric="cosine")
    scores = []
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        if not same.any():
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == u].mean() for u in uniq if u != labels[i])
        scores.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(scores)) if scores else -1.0


def _merge_adjacent(turns: list[SpeakerTurn],
                    gap: float = 0.4) -> list[SpeakerTurn]:
    if not turns:
        return []
    turns = sorted(turns, key=lambda t: t.start)
    out = [turns[0]]
    for t in turns[1:]:
        prev = out[-1]
        if t.speaker == prev.speaker and t.start - prev.end <= gap:
            out[-1] = SpeakerTurn(speaker=prev.speaker, start=prev.start,
                                  end=max(prev.end, t.end),
                                  confidence=min(prev.confidence, t.confidence))
        else:
            out.append(t)
    return out


def _find_overlaps(turns: list[SpeakerTurn]) -> list[tuple[float, float]]:
    """Regions where two different speakers are simultaneously active."""
    events = sorted(turns, key=lambda t: t.start)
    out: list[tuple[float, float]] = []
    for i, a in enumerate(events):
        for b in events[i + 1:]:
            if b.start >= a.end:
                break
            if b.speaker != a.speaker:
                lo, hi = max(a.start, b.start), min(a.end, b.end)
                if hi - lo > 0.1:
                    out.append((round(lo, 3), round(hi, 3)))
    return out


def build_diarizer(cfg: DiarizationConfig,
                   hf_token: str | None) -> DiarizationEngine | None:
    if not cfg.enabled:
        return None
    if cfg.engine == "spectral":
        return SpectralDiarizer(cfg)
    return PyannoteDiarizer(cfg, hf_token)
