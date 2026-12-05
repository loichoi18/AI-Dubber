#!/usr/bin/env python3
"""Build and deploy the Hugging Face Space using only python.exe.

Windows Smart App Control can block pip.exe and hf.exe. This script uses the
huggingface_hub Python API instead, so it only ever runs python.exe.

Usage (from the project folder):
    python -m pip install -U huggingface_hub
    python scripts/deploy_space.py                  # build + create + upload
    python scripts/deploy_space.py --set-secret     # also copy GEMINI_API_KEY from .env
    python scripts/deploy_space.py --logs           # show the Space's status only
"""
from __future__ import annotations

import argparse
import getpass
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist" / "hf_space"
DEFAULT_NAME = "ai-dubbing-en-vi"


def _api():
    try:
        from huggingface_hub import HfApi, get_token, login
    except ImportError:
        sys.exit("huggingface_hub is not installed.\n"
                 "  python -m pip install -U huggingface_hub")
    if not get_token():
        print("Paste a Hugging Face token with WRITE access "
              "(https://huggingface.co/settings/tokens). Input is hidden.")
        token = getpass.getpass("HF token: ").strip()
        if not token:
            sys.exit("No token given.")
        login(token=token, add_to_git_credential=False)
    return HfApi()


def _gemini_key_from_env() -> str | None:
    env = ROOT / ".env"
    if not env.exists():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip() or None
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=DEFAULT_NAME, help="Space name")
    ap.add_argument("--private", action="store_true",
                    help="create the Space as private (default: public)")
    ap.add_argument("--set-secret", action="store_true",
                    help="copy GEMINI_API_KEY from .env into the Space secrets")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--logs", action="store_true",
                    help="only print the Space status and exit")
    args = ap.parse_args()

    api = _api()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.name}"
    url = f"https://huggingface.co/spaces/{repo_id}"

    if args.logs:
        rt = api.get_space_runtime(repo_id)
        print(f"{repo_id}: {rt.stage}  (hardware: {rt.hardware})")
        if rt.raw.get("errorMessage"):
            print("\nError:\n" + rt.raw["errorMessage"])
        print(f"\nFull logs: {url}?logs=build")
        return 0

    if not args.skip_build:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_space.py")],
                       check=True)

    print(f"\nCreating {repo_id} (if it does not exist)...")
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio",
                    space_hardware="cpu-basic", private=args.private,
                    exist_ok=True)

    if args.set_secret:
        key = _gemini_key_from_env()
        if not key:
            sys.exit("GEMINI_API_KEY is empty in .env - fill it in first.")
        api.add_space_secret(repo_id, "GEMINI_API_KEY", key)
        print("GEMINI_API_KEY secret set.")

    print(f"Uploading {DIST} ...")
    api.upload_folder(folder_path=str(DIST), repo_id=repo_id, repo_type="space",
                      commit_message="Deploy from local build")
    print(f"\nDone. The Space is building now (first build ~10-15 min):\n  {url}")
    print("Check progress with:  python scripts/deploy_space.py --logs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
