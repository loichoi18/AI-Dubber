#!/usr/bin/env python3
"""Assemble the Hugging Face Space folder in dist/hf_space.

The Space needs the `app/` package next to its entry point, but the repo keeps
the Space-only files (UI, CPU config, requirements, sample videos) separate in
deploy/hf_space so the main project stays clean. This script merges the two.

Usage:
    python scripts/build_space.py
    hf upload <user>/<space> dist/hf_space . --type space
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deploy" / "hf_space"
DIST = ROOT / "dist" / "hf_space"

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store")
MAX_EXAMPLE_MB = 50


def main() -> int:
    if DIST.exists():
        shutil.rmtree(DIST)
    shutil.copytree(SRC, DIST, ignore=IGNORE)
    shutil.copytree(ROOT / "app", DIST / "app", ignore=IGNORE)
    for name in ("default.yaml", "voices_vi.yaml"):
        shutil.copy2(ROOT / "configs" / name, DIST / "configs" / name)

    examples = sorted((DIST / "examples").glob("*.mp4"))
    for f in examples:
        mb = f.stat().st_size / 1e6
        if mb > MAX_EXAMPLE_MB:
            print(f"WARNING: {f.name} is {mb:.0f} MB - trim it, large files slow the Space down")

    n_files = sum(1 for p in DIST.rglob("*") if p.is_file())
    print(f"Built {DIST}  ({n_files} files, {len(examples)} example videos)")
    if not any(p.name.endswith("_vi.mp4") for p in examples):
        print("Note: no sample videos yet. Run scripts/make_space_sample.py first "
              "if you want the 'Kết quả mẫu' tab filled in.")
    print("\nNext:\n  hf upload <user>/<space> dist/hf_space . --type space")
    return 0


if __name__ == "__main__":
    sys.exit(main())
