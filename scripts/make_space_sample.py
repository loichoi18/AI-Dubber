#!/usr/bin/env python3
"""Render a full-quality before/after sample for the Space's 'Kết quả mẫu' tab.

Runs on your own machine (GPU) with the normal config, then copies three files
into deploy/hf_space/examples/:

    <name>_en.mp4    the (trimmed) original
    <name>_vi.mp4    the dubbed result
    <name>_qc.json   the QC report, shown under the videos

Usage:
    python scripts/make_space_sample.py clip.mp4 --name interview --max-seconds 60
    python scripts/make_space_sample.py clip.mp4 --name interview --start 30 --max-seconds 45 --min-speakers 2 --max-speakers 2
    python scripts/make_space_sample.py clip.mp4 --name narration --tts gemini --min-speakers 1 --max-speakers 1
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXAMPLES = ROOT / "deploy" / "hf_space" / "examples"


def trim(src: Path, dst: Path, start: float, seconds: float) -> None:
    """Cut a frame-accurate clip; the trimmed file becomes the pipeline input."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-i", str(src),
           "-t", str(seconds), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--name", required=True, help="short id, e.g. 'interview'")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--separation", default="auto", choices=["auto", "force", "skip"])
    ap.add_argument("--tts", choices=["vieneu", "gemini", "google", "elevenlabs", "espeak"],
                    help="override the TTS provider (gemini avoids local DLLs)")
    ap.add_argument("--syllable-rate", type=float,
                    help="Vietnamese syllables/second of the chosen voice")
    args = ap.parse_args()

    from app.config.settings import AppConfig, Secrets
    from app.pipeline.runner import Pipeline, RunOptions

    EXAMPLES.mkdir(parents=True, exist_ok=True)
    en = EXAMPLES / f"{args.name}_en.mp4"
    vi = EXAMPLES / f"{args.name}_vi.mp4"
    qc_out = EXAMPLES / f"{args.name}_qc.json"

    print(f"Trimming {args.input.name} -> {en.name} ({args.max_seconds:.0f}s from {args.start:.0f}s)")
    trim(args.input, en, args.start, args.max_seconds)

    overrides: dict = {"separation": {"mode": args.separation}}
    if args.min_speakers or args.max_speakers:
        overrides["diarization"] = {"min_speakers": args.min_speakers,
                                    "max_speakers": args.max_speakers}
    if args.tts:
        # Use the same engine as fallback so the run does not detour through
        # VieNeu (whose DLLs Windows Smart App Control may block).
        overrides["tts"] = {"provider": args.tts, "fallback": args.tts}
    if args.syllable_rate:
        overrides["timing"] = {"vi_syllable_rate": args.syllable_rate}
    cfg = AppConfig.load(None, overrides)
    pipeline = Pipeline(cfg, Secrets(), RunOptions(input_path=en, output_path=vi))
    _job, report, produced = pipeline.run()
    print(report.render())

    qc_src = pipeline.ck.root / "14_qc_report.json"
    if qc_src.exists():
        shutil.copy2(qc_src, qc_out)
    else:
        data = asdict(report) if is_dataclass(report) else report.model_dump()
        qc_out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    if not produced:
        print("No output video was produced.")
        return 1
    print(f"\nSample ready:\n  {en}\n  {vi}\n  {qc_out}")
    log_text = (pipeline.ck.root / "run.jsonl").read_text(encoding="utf-8") \
        if (pipeline.ck.root / "run.jsonl").exists() else ""
    if "falling back to TTS provider: espeak" in log_text:
        print("\nWARNING: this sample used the robotic espeak voice. "
              "Re-run with --tts gemini before showcasing it.")
    if report.verdict == "fail":
        print("\nQC verdict is FAIL - consider a different clip before showcasing it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
