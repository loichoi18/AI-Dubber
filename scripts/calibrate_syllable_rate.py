#!/usr/bin/env python3
"""Calibrate the Vietnamese speaking rate for the configured TTS voice.

`timing.vi_syllable_rate` defaults to 5.8 syllables/second, which is an
ESTIMATE, not a measurement — and the entire duration-fitting system depends on
it. Run this before trusting any fit numbers.

It synthesises Vietnamese sentences of known syllable count, measures the real
durations, and fits:

        duration = syllables / rate + intercept

The intercept matters: it captures per-utterance onset and offset overhead,
and ignoring it is why naive rate models underestimate short lines.

Usage:
    python scripts/calibrate_syllable_rate.py --tts espeak
    python scripts/calibrate_syllable_rate.py --tts google --voice vi-VN-Chirp3-HD-Kore
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from app.config.settings import AppConfig, Secrets  # noqa: E402
from app.timing.budget import count_syllables  # noqa: E402
from app.tts.engines import build_tts  # noqa: E402

# Natural Vietnamese sentences spanning a wide range of lengths. Short lines
# matter most — they are where a bad intercept does the most damage.
SENTENCES = [
    "Dạ.",
    "Cảm ơn anh.",
    "Mình đi thôi.",
    "Chuyện gì đã xảy ra?",
    "Chúng ta phải đi ngay bây giờ.",
    "Cầu đã đóng từ một tiếng trước rồi.",
    "Anh biết là tối nay không còn cách nào khác.",
    "Con đường ven sông mùa đông năm nào cũng ngập rất nặng.",
    "Nếu mình không đi ngay bây giờ thì sẽ không kịp chuyến tàu cuối cùng.",
    "Tôi đã nói với họ nhiều lần rằng kế hoạch này cần được xem xét lại "
    "một cách cẩn thận.",
    "Sau khi hoàn thành báo cáo, chúng tôi sẽ gửi cho anh bản đầy đủ để anh "
    "kiểm tra lại toàn bộ số liệu trước cuộc họp.",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tts", default=None, help="vieneu | gemini | google | elevenlabs | espeak")
    ap.add_argument("--voice", default=None, help="Voice id (default: first available)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--repeats", type=int, default=1,
                    help="Synthesise each sentence N times and average.")
    args = ap.parse_args()

    overrides = {"tts": {"provider": args.tts}} if args.tts else {}
    cfg = AppConfig.load(args.config, overrides)
    engine = build_tts(cfg.tts, Secrets())

    voice_id = args.voice
    if not voice_id:
        pool = engine.list_voices()
        if not pool:
            print("ERROR: no voices available from this engine.", file=sys.stderr)
            return 1
        voice_id = pool[0].id

    print(f"Calibrating {engine.name} / {voice_id}")
    print(f"{len(SENTENCES)} sentences x {args.repeats} repeat(s)\n")
    print(f"{'syllables':>10}  {'duration':>9}  {'syl/sec':>8}  text")
    print("-" * 74)

    xs: list[float] = []
    ys: list[float] = []
    with tempfile.TemporaryDirectory() as td:
        for i, text in enumerate(SENTENCES):
            n = count_syllables(text)
            durations = []
            for r in range(args.repeats):
                out = Path(td) / f"cal_{i}_{r}.wav"
                try:
                    durations.append(
                        engine.generate(text, voice_id, out, pace=1.0).duration_s)
                except Exception as e:
                    print(f"  skipped (synthesis failed): {e}", file=sys.stderr)
            if not durations:
                continue
            d = float(np.mean(durations))
            xs.append(n)
            ys.append(d)
            print(f"{n:>10}  {d:>8.2f}s  {n/d:>8.2f}  {text[:40]}")

    if len(xs) < 3:
        print("\nERROR: too few successful measurements to fit a rate.",
              file=sys.stderr)
        return 1

    # duration = a * syllables + b   →   rate = 1/a, intercept = b
    a, b = np.polyfit(np.array(xs), np.array(ys), 1)
    rate = 1.0 / a if a > 0 else 0.0
    residuals = np.array(ys) - (a * np.array(xs) + b)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    naive = float(np.sum(xs) / np.sum(ys))

    print("\n" + "=" * 74)
    print(f"  fitted rate        {rate:.3f} syllables/second")
    print(f"  fitted intercept   {b:+.3f} s per utterance")
    print(f"  fit RMSE           {rmse:.3f} s")
    print(f"  naive mean rate    {naive:.3f} syl/s (ignores the intercept)")
    print(f"  default in config  {cfg.timing.vi_syllable_rate:.3f} syl/s")
    print("=" * 74)
    print("\nPut these in configs/default.yaml:\n")
    print("timing:")
    print(f"  vi_syllable_rate: {rate:.2f}")
    print(f"  vi_syllable_intercept: {max(0.0, b):.3f}")
    print("\nOr pass --syllable-rate on the command line.")
    if abs(rate - cfg.timing.vi_syllable_rate) > 1.0:
        print(f"\nNOTE: the measured rate differs from the configured default "
              f"by {abs(rate - cfg.timing.vi_syllable_rate):.1f} syl/s. "
              f"Using the default would systematically mis-budget every line.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
