#!/usr/bin/env python3
"""Pre-fetch every model the pipeline needs.

Idempotent. Verifies the Hugging Face token against the gated pyannote repos
with a clear, actionable message — a first run that dies with a 401 traceback
three minutes into a download is a bad first run.

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --skip-diarization
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import AppConfig, Secrets  # noqa: E402

OK, WARN, FAIL = "  [ok]  ", "  [warn]", "  [FAIL]"


def _size(path: Path) -> str:
    if not path.exists():
        return "-"
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return f"{total / 1e9:.2f} GB" if total > 1e9 else f"{total / 1e6:.0f} MB"


def fetch_whisper(cfg: AppConfig) -> bool:
    print(f"\nASR — faster-whisper {cfg.asr.model}")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print(f"{FAIL} faster-whisper is not installed")
        print("        pip install 'ai-video-dubbing[speech]'")
        return False
    try:
        WhisperModel(cfg.asr.model, device="cpu", compute_type="int8")
        print(f"{OK} downloaded and loadable")
        return True
    except Exception as e:
        print(f"{FAIL} {e}")
        print("        Check network access to huggingface.co and free disk space.")
        return False


def fetch_alignment(cfg: AppConfig) -> bool:
    print("\nAlignment — wav2vec2 forced alignment (English)")
    try:
        import whisperx
    except ImportError:
        print(f"{WARN} whisperx is not installed — the pipeline will fall back")
        print("        to proportional word timing, which is less precise.")
        return False
    try:
        whisperx.load_align_model(language_code="en", device="cpu")
        print(f"{OK} downloaded and loadable")
        return True
    except Exception as e:
        print(f"{WARN} {e}")
        return False


def fetch_diarization(cfg: AppConfig, secrets: Secrets) -> bool:
    print(f"\nDiarization — {cfg.diarization.model}")
    try:
        from pyannote.audio import Pipeline
    except ImportError:
        print(f"{WARN} pyannote.audio is not installed — the spectral fallback")
        print("        will be used, which is materially less accurate.")
        return False

    token = secrets.get("hf")
    if not token:
        print(f"{FAIL} HF_TOKEN is not set")
        print("        pyannote weights are MIT licensed but gated. To enable:")
        print("          1. Accept https://huggingface.co/pyannote/speaker-diarization-3.1")
        print("          2. Accept https://huggingface.co/pyannote/segmentation-3.0")
        print("          3. Create a read token at https://huggingface.co/settings/tokens")
        print("          4. Put it in .env as HF_TOKEN=hf_...")
        return False
    try:
        Pipeline.from_pretrained(cfg.diarization.model, use_auth_token=token)
        print(f"{OK} downloaded and loadable")
        return True
    except Exception as e:
        msg = str(e)
        print(f"{FAIL} {msg[:160]}")
        if "gated" in msg.lower() or "401" in msg or "403" in msg:
            print("        This almost always means the model conditions have not")
            print("        been accepted on Hugging Face with THIS account, or the")
            print("        token lacks read access. See the two links above.")
        return False


def fetch_demucs(cfg: AppConfig) -> bool:
    print(f"\nSeparation — demucs {cfg.separation.model}")
    try:
        from demucs.pretrained import get_model
    except ImportError:
        print(f"{WARN} demucs is not installed — background music will not be")
        print("        preserved (the whole audio track is replaced instead).")
        print("        pip install 'ai-video-dubbing[separation]'")
        return False
    try:
        get_model(cfg.separation.model)
        print(f"{OK} downloaded and loadable")
        return True
    except Exception as e:
        print(f"{WARN} {e}")
        return False


def fetch_silero(cfg: AppConfig) -> bool:
    print("\nVAD — Silero v5")
    try:
        import torch
    except ImportError:
        print(f"{WARN} torch is not installed — WebRTC VAD will be used instead")
        return False
    try:
        from app.vad.engines import SILERO_REPO
        torch.hub.load(SILERO_REPO, "silero_vad",
                       force_reload=False, onnx=True, trust_repo=True)
        print(f"{OK} downloaded and loadable")
        return True
    except Exception as e:
        print(f"{WARN} {e} — WebRTC VAD will be used instead")
        return False


def check_espeak() -> bool:
    print("\nOffline TTS — espeak-ng")
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        print(f"{OK} available (robotic fallback voice only)")
        return True
    print(f"{WARN} not installed. Optional, but without it a run with no TTS")
    print("        credentials has no fallback at all.")
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-diarization", action="store_true")
    ap.add_argument("--skip-separation", action="store_true")
    args = ap.parse_args()

    cfg = AppConfig.load(args.config)
    secrets = Secrets()

    print("=" * 70)
    print(" Downloading models for ai-video-dubbing")
    print("=" * 70)

    results = {
        "ASR": fetch_whisper(cfg),
        "alignment": fetch_alignment(cfg),
        "VAD": fetch_silero(cfg),
        "espeak": check_espeak(),
    }
    if not args.skip_diarization:
        results["diarization"] = fetch_diarization(cfg, secrets)
    if not args.skip_separation:
        results["separation"] = fetch_demucs(cfg)

    cache = Path.home() / ".cache" / "huggingface"
    print("\n" + "=" * 70)
    for name, ok in results.items():
        print(f"  {name:<14} {'ready' if ok else 'NOT READY'}")
    print(f"\n  Hugging Face cache: {_size(cache)}")
    print("=" * 70)

    if not results["ASR"]:
        print("\nASR is required. Without it, the only way to transcribe is to")
        print("supply an existing subtitle file with --transcript.")
        return 1
    print("\nReady. Try:  python -m app doctor")
    return 0


if __name__ == "__main__":
    sys.exit(main())
