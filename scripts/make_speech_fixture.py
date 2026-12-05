#!/usr/bin/env python3
"""Build a realistic two-speaker English test video with a music bed.

Uses espeak-ng with two distinct voices (different pitch/speed) so diarization
and voice assignment have genuinely different speakers to separate. Also emits
the matching ground-truth SRT so the transcript-file ASR path can be exercised
offline.
"""
from __future__ import annotations

import sys

# Windows consoles default to a legacy codepage that cannot encode Vietnamese
# or box-drawing characters; force UTF-8 before printing anything.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError, OSError):
    pass


import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"

# (speaker, espeak voice, pitch, speed, text)
DIALOGUE = [
    ("A", "en-us+f3", 65, 150, "We need to leave immediately."),
    ("B", "en-us+m3", 35, 145, "Why? What happened out there?"),
    ("A", "en-us+f3", 65, 150, "The bridge is closed. They shut it an hour ago."),
    ("B", "en-us+m3", 35, 145, "Then we take the river road instead."),
    ("A", "en-us+f3", 65, 150, "That road floods every single winter."),
    ("B", "en-us+m3", 35, 145, "I know. We have no other choice tonight."),
    ("A", "en-us+f3", 65, 150, "Fine. Get your coat and let us go."),
    ("B", "en-us+m3", 35, 145, "Give me two minutes to pack the maps."),
]

GAP = 0.45  # seconds of silence between lines


def synth_line(idx: int, voice: str, pitch: int, speed: int,
               text: str, out_dir: Path) -> tuple[Path, float]:
    wav = out_dir / f"line_{idx:02d}.wav"
    subprocess.run(
        ["espeak-ng", "-v", voice, "-p", str(pitch), "-s", str(speed),
         "-w", str(wav), text],
        check=True, capture_output=True,
    )
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(wav)],
        capture_output=True, text=True, check=True).stdout.strip())
    return wav, dur


def srt_ts(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    tmp = FIXTURES / "_lines"
    tmp.mkdir(exist_ok=True)

    print("Synthesising dialogue with espeak-ng (two distinct voices)...")
    parts: list[tuple[Path, float, float, str, str]] = []
    cursor = 0.6                                   # lead-in silence
    for i, (spk, voice, pitch, speed, text) in enumerate(DIALOGUE):
        wav, dur = synth_line(i, voice, pitch, speed, text, tmp)
        parts.append((wav, cursor, cursor + dur, spk, text))
        print(f"  {spk} [{cursor:6.2f} → {cursor+dur:6.2f}]  {text}")
        cursor += dur + GAP
    total = cursor + 0.6

    # Build the dialogue track by placing each line at its absolute timestamp.
    inputs: list[str] = []
    filters: list[str] = []
    for i, (wav, start, _end, _spk, _txt) in enumerate(parts):
        inputs += ["-i", str(wav)]
        filters.append(f"[{i}:a]aresample=48000,adelay={int(start*1000)}|"
                       f"{int(start*1000)},apad[a{i}]")
    mix = "".join(f"[a{i}]" for i in range(len(parts)))
    filters.append(f"{mix}amix=inputs={len(parts)}:duration=longest:"
                   f"normalize=0,atrim=0:{total:.3f},volume=2.0[dlg]")
    dialogue = FIXTURES / "_dialogue.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
         "-filter_complex", ";".join(filters), "-map", "[dlg]",
         "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dialogue)],
        check=True, capture_output=True)

    # A music bed: two detuned tones with slow tremolo. Real background energy
    # for the separation probe to measure.
    music = FIXTURES / "_music.wav"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"sine=frequency=196:duration={total:.3f}:sample_rate=48000",
        "-f", "lavfi", "-i", f"sine=frequency=294:duration={total:.3f}:sample_rate=48000",
        "-filter_complex",
        "[0:a][1:a]amix=inputs=2,tremolo=f=0.4:d=0.6,volume=0.10,"
        "aformat=channel_layouts=stereo[m]",
        "-map", "[m]", "-c:a", "pcm_s16le", str(music),
    ], check=True, capture_output=True)

    # Two variants: with music (Option C) and speech-only (Option A).
    for name, with_music in (("two_speakers_music", True), ("two_speakers_clean", False)):
        out = FIXTURES / f"{name}.mp4"
        if with_music:
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i",
                f"testsrc2=size=640x360:rate=25:duration={total:.3f}",
                "-i", str(dialogue), "-i", str(music),
                "-filter_complex", "[1:a][2:a]amix=inputs=2:duration=first:normalize=0[a]",
                "-map", "0:v", "-map", "[a]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
            ]
        else:
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i",
                f"testsrc2=size=640x360:rate=25:duration={total:.3f}",
                "-i", str(dialogue),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
            ]
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"  built {out.name}  ({out.stat().st_size:,} bytes)")

    # Also produce an .mkv so the acceptance test can use a non-MP4 input.
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(FIXTURES / "two_speakers_music.mp4"),
        "-c", "copy", str(FIXTURES / "two_speakers_music.mkv"),
    ], check=True, capture_output=True)
    print(f"  built two_speakers_music.mkv")

    # Ground-truth SRT — lets the pipeline run offline via --transcript.
    srt = []
    for i, (_wav, start, end, _spk, text) in enumerate(parts, start=1):
        srt.append(f"{i}\n{srt_ts(start)} --> {srt_ts(end)}\n{text}\n")
    (FIXTURES / "two_speakers.srt").write_text("\n".join(srt), encoding="utf-8")
    print(f"  built two_speakers.srt ({len(parts)} cues)")

    # Vietnamese reference translation, so the TTS/timing/mixing stages can be
    # exercised with genuine Vietnamese text when no LLM key is configured.
    vi = [
        "Chúng ta phải đi ngay bây giờ.",
        "Sao vậy? Ngoài đó có chuyện gì thế?",
        "Cầu đóng rồi. Họ chặn từ một tiếng trước.",
        "Vậy thì mình đi đường ven sông.",
        "Đường đó mùa đông nào cũng ngập.",
        "Anh biết. Nhưng tối nay không còn cách nào khác.",
        "Thôi được. Lấy áo khoác rồi đi.",
        "Cho anh hai phút để xếp mấy tấm bản đồ.",
    ]
    srt_vi = []
    for i, ((_w, start, end, _s, _t), text) in enumerate(zip(parts, vi), start=1):
        srt_vi.append(f"{i}\n{srt_ts(start)} --> {srt_ts(end)}\n{text}\n")
    (FIXTURES / "two_speakers_vi.srt").write_text("\n".join(srt_vi), encoding="utf-8")
    print(f"  built two_speakers_vi.srt (reference Vietnamese)")

    print(f"\nTotal duration: {total:.2f}s, {len(parts)} lines, 2 speakers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
