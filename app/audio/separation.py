"""Source separation and the Option A/C decision.

The pipeline does not commit to one strategy for all inputs. It probes a short
window first and measures how much non-vocal energy the mix actually contains:

  R < threshold  →  Option A: replace the whole track. Correct for lectures,
                    talking heads and screen recordings, and it skips minutes
                    of Demucs on the most common input type.
  R >= threshold →  Option C: full separation, keep the background for the mix.

Option B (remove dialogue, keep background) is never selected explicitly — it
is Option C with the vocals stem discarded, which is strictly better because
the separated vocals are also a cleaner ASR input than the raw mix.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from app.audio.io import read, rms, write
from app.config.settings import SeparationConfig
from app.core.errors import EngineUnavailableError
from app.core.logging import get_logger
from app.core.models import SeparationDecision, SeparationOption
from app.media.extract import extract_window
from app.utils.gpu import release, resolve_device

STEMS = ("vocals", "drums", "bass", "other")


def _demucs_available() -> bool:
    try:
        import demucs.separate  # noqa: F401
        return True
    except ImportError:
        return False


def run_demucs(src: Path, out_dir: Path, cfg: SeparationConfig) -> dict[str, Path]:
    """Run Demucs and return the stem paths."""
    if not _demucs_available():
        raise EngineUnavailableError(
            "demucs is not installed",
            stage="separation", component="demucs",
            action=("pip install demucs, or set separation.mode: skip to "
                    "replace the whole audio track instead."),
        )
    log = get_logger()
    device = resolve_device(cfg.device, need_gb=3.0, stage="separation")
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = ["--name", cfg.model, "--out", str(out_dir), "--device", device,
            "--segment", str(cfg.segment), str(src)]
    log.info("separation", f"demucs {cfg.model} on {device} "
                           f"(segment={cfg.segment}s)")
    try:
        import demucs.separate
        demucs.separate.main(argv)
    except SystemExit as e:                # demucs calls sys.exit on failure
        if e.code not in (0, None):
            raise EngineUnavailableError(
                f"demucs exited with code {e.code}",
                stage="separation", component="demucs",
                action="Try --separation skip, or reduce separation.segment.",
            ) from e
    except Exception as e:
        raise EngineUnavailableError(
            f"demucs failed: {e}", stage="separation", component="demucs",
            action=("On a 6 GB GPU try separation.segment: 7 or lower, or set "
                    "separation.device: cpu."),
        ) from e
    finally:
        release()

    stem_dir = out_dir / cfg.model / src.stem
    found = {name: stem_dir / f"{name}.wav" for name in STEMS
             if (stem_dir / f"{name}.wav").exists()}
    if "vocals" not in found:
        raise EngineUnavailableError(
            f"demucs produced no vocals stem in {stem_dir}",
            stage="separation", component="demucs",
            action="Check the demucs version and model name.",
        )
    return found


def background_energy_ratio(stems: dict[str, Path]) -> float:
    """R = RMS(non-vocal stems) / RMS(full mix)."""
    voc, _ = read(stems["vocals"], mono=True)
    bg = None
    for name in ("drums", "bass", "other"):
        if name not in stems:
            continue
        data, _ = read(stems[name], mono=True)
        bg = data if bg is None else bg[:len(data)] + data[:len(bg)]
    if bg is None:
        return 0.0
    n = min(len(voc), len(bg))
    total = voc[:n] + bg[:n]
    denom = rms(total)
    return float(rms(bg[:n]) / denom) if denom > 1e-9 else 0.0


def decide_and_separate(master: Path, work_dir: Path,
                        cfg: SeparationConfig) -> SeparationDecision:
    """Probe, decide Option A or C, and separate if warranted."""
    log = get_logger()
    work_dir.mkdir(parents=True, exist_ok=True)

    if cfg.mode == "skip":
        return SeparationDecision(
            option=SeparationOption.A_REPLACE_ALL, engine="none",
            rationale="separation disabled by configuration (--separation skip)",
        )

    if not _demucs_available():
        log.warn("separation", "demucs is not installed — falling back to "
                               "Option A (the original audio is replaced, so "
                               "any music or effects are lost)")
        return SeparationDecision(
            option=SeparationOption.A_REPLACE_ALL, engine="unavailable",
            rationale="demucs not installed; whole audio track replaced",
        )

    # ── probe on a short window rather than the whole file ──
    if cfg.mode == "auto":
        try:
            ratio = _probe(master, work_dir, cfg)
        except EngineUnavailableError as e:
            log.warn("separation", f"probe failed ({e.cause}) — defaulting to "
                                   "Option C to avoid discarding a music bed")
            ratio = 1.0
        if ratio < cfg.background_threshold:
            log.info("separation", f"background energy ratio {ratio:.3f} < "
                                   f"{cfg.background_threshold} → Option A "
                                   f"(speech-dominant; skipping separation)")
            return SeparationDecision(
                option=SeparationOption.A_REPLACE_ALL,
                background_energy_ratio=round(ratio, 4),
                threshold=cfg.background_threshold,
                probe_window_s=cfg.probe_window_s, engine=cfg.model,
                rationale=("negligible non-vocal energy — the original track "
                           "carries essentially only speech"),
            )
        log.info("separation", f"background energy ratio {ratio:.3f} ≥ "
                               f"{cfg.background_threshold} → Option C "
                               f"(separating to preserve the background)")
    else:
        ratio = 1.0
        log.info("separation", "separation forced → Option C")

    # ── full separation ──
    stems = run_demucs(master, work_dir / "stems", cfg)
    vocals = work_dir / "vocals.wav"
    background = work_dir / "background.wav"
    shutil.copy2(stems["vocals"], vocals)
    _sum_background(stems, background)

    return SeparationDecision(
        option=SeparationOption.C_SEPARATE_REMIX,
        background_energy_ratio=round(ratio, 4),
        threshold=cfg.background_threshold,
        probe_window_s=cfg.probe_window_s,
        rationale="non-vocal content present; background preserved for the mix",
        vocals_path=str(vocals), background_path=str(background),
        engine=cfg.model,
    )


def _probe(master: Path, work_dir: Path, cfg: SeparationConfig) -> float:
    """Separate a representative window and measure the background ratio."""
    from app.media.ffmpeg import audio_duration
    total = audio_duration(master)
    window = min(cfg.probe_window_s, max(5.0, total))
    start = max(0.0, (total - window) / 2)      # middle is more representative
    probe_dir = work_dir / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    sample = extract_window(master, probe_dir / "sample.wav", start, window)
    stems = run_demucs(sample, probe_dir / "stems", cfg)
    return background_energy_ratio(stems)


def _sum_background(stems: dict[str, Path], out: Path) -> Path:
    """background = drums + bass + other (everything that is not the voice)."""
    acc = None
    sr = 48000
    for name in ("drums", "bass", "other"):
        if name not in stems:
            continue
        data, sr = read(stems[name])
        if data.ndim == 1:
            data = np.stack([data, data], axis=1)
        if acc is None:
            acc = data
        else:
            n = min(len(acc), len(data))
            acc = acc[:n] + data[:n]
    if acc is None:
        acc = np.zeros((sr, 2), dtype=np.float32)
    peak = float(np.max(np.abs(acc))) if acc.size else 0.0
    if peak > 1.0:
        acc = acc / peak
    return write(out, acc, sr, subtype="PCM_24")
