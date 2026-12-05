#!/usr/bin/env python3
"""Smoke-test the local VieNeu-TTS install.

Reports timings for import, model load, voice enumeration and one synthesis, so
a slow first run (weights download) is distinguishable from a hang.

Usage:
    python scripts/probe_vieneu.py [output.wav]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError, OSError):
    pass

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("vieneu_test.wav")
TEXT = "Chúng ta phải đi ngay bây giờ."


def main() -> int:
    t0 = time.time()

    def mark(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    try:
        from vieneu import Vieneu
    except ImportError as e:
        print(f"FAIL: vieneu is not installed ({e})")
        print("      pip install vieneu")
        return 1
    mark("imported vieneu")

    engine = Vieneu()
    mark("model loaded")

    presets = engine.list_preset_voices()
    mark(f"{len(presets)} preset voices")
    for entry in presets[:12]:
        print(f"         {entry!r}", flush=True)

    first = presets[0]
    voice = first[1] if isinstance(first, (list, tuple)) and len(first) > 1 else (
        first.get("id") if isinstance(first, dict) else first)
    mark(f"synthesising with voice={voice!r}")

    audio = engine.infer(TEXT, voice=voice)
    mark("infer() returned")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    engine.save(audio, str(OUT))
    size = OUT.stat().st_size if OUT.exists() else 0
    mark(f"saved {OUT} ({size:,} bytes)")

    # Report the measured speaking rate — the number the timing system needs.
    import wave
    try:
        with wave.open(str(OUT), "rb") as wf:
            dur = wf.getnframes() / wf.getframerate()
            rate = wf.getframerate()
    except Exception:
        from app.media.ffmpeg import audio_duration
        dur, rate = audio_duration(OUT), 0
    syllables = len(TEXT.split())
    print()
    print(f"  duration      {dur:.2f}s")
    print(f"  sample rate   {rate} Hz")
    print(f"  syllables     {syllables}")
    print(f"  rate          {syllables / dur:.2f} syllables/second")
    print()
    print("OK — VieNeu-TTS works locally with no API key.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
