"""Gradio demo for the EN -> VI dubbing pipeline, sized for a free CPU Space.

Two tabs:
  1. Sample results - before/after clips rendered offline on an RTX 4050 with
     the full-quality stack (large-v3, WhisperX, Demucs, VieNeu).
  2. Live demo - the same pipeline on short clips, with a lighter CPU config.

The live run uses GEMINI_API_KEY from the Space secrets for translation.
Everything else (ASR, diarization, TTS, mixing) runs inside the Space.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import gradio as gr

from app.config.settings import AppConfig, Secrets
from app.core.errors import DubbingError
from app.pipeline.runner import Pipeline, RunOptions

ROOT = Path(__file__).resolve().parent
SPACE_CONFIG = ROOT / "configs" / "space.yaml"
EXAMPLES = ROOT / "examples"

MAX_SECONDS = int(os.getenv("DUB_MAX_SECONDS", "45"))


# ── helpers ────────────────────────────────────────────────────────────────

def _duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, timeout=30,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _qc_markdown(report) -> str:
    verdict = {"pass": "✅ PASS", "warn": "⚠️ WARN", "fail": "❌ FAIL"}[report.verdict]
    lines = [
        f"### QC: {verdict}",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---|",
        f"| Số câu | {report.total_segments} |",
        f"| Câu vừa khung thời gian | {report.fitted_segments} ({report.fit_rate:.0%}) |",
        f"| Stretch trung bình | {report.mean_stretch:.3f} |",
        f"| Drift tích lũy | {report.cumulative_drift_s:.2f}s |",
        f"| Số người nói | {report.speakers} |",
    ]
    if report.blocking:
        lines += ["", "**Lỗi chặn:** " + "; ".join(report.blocking)]
    if report.warnings:
        lines += ["", "**Cảnh báo:** " + "; ".join(report.warnings)]
    return "\n".join(lines)


# ── live run ───────────────────────────────────────────────────────────────

def dub(video: str | None, keep_music: bool, speakers: str,
        progress=gr.Progress()):
    if not video:
        raise gr.Error("Hãy tải lên một video tiếng Anh.")
    if not Secrets().get("gemini"):
        raise gr.Error("Space chưa có GEMINI_API_KEY trong Settings → Secrets.")

    src = Path(video)
    dur = _duration(src)
    if dur <= 0:
        raise gr.Error("Không đọc được file này. Hãy thử .mp4 hoặc .mov.")
    if dur > MAX_SECONDS:
        raise gr.Error(f"Video dài {dur:.0f}s. Bản demo CPU chỉ nhận tối đa "
                       f"{MAX_SECONDS}s, hãy cắt ngắn lại.")

    # One private work dir per request: handlers can run concurrently.
    work = Path(tempfile.mkdtemp(prefix="dub_"))
    out = work / f"{src.stem}_vi.mp4"

    overrides: dict = {
        "runtime": {"work_dir": str(work / "jobs")},
        "separation": {"mode": "auto" if keep_music else "skip"},
    }
    if speakers != "Tự động":
        n = int(speakers)
        overrides["diarization"] = {"min_speakers": n, "max_speakers": n}

    progress(0.05, desc="Đang chạy pipeline (thường mất 2-5 phút trên CPU)...")
    t0 = time.time()
    try:
        cfg = AppConfig.load(SPACE_CONFIG, overrides)
        pipeline = Pipeline(cfg, Secrets(), RunOptions(input_path=src, output_path=out))
        _job, report, produced = pipeline.run()
    except DubbingError as e:
        raise gr.Error(e.render()) from e
    elapsed = time.time() - t0

    if not produced or not Path(produced).exists():
        raise gr.Error("Pipeline chạy xong nhưng không tạo được video.")

    vi_srt = out.with_suffix(".vi.srt")
    en_srt = out.with_suffix(".en.srt")
    qc = _qc_markdown(report) + f"\n\nThời gian chạy: **{elapsed:.0f}s** cho {dur:.0f}s video."
    qc_json = pipeline.ck.root / "14_qc_report.json"
    if qc_json.exists():
        qc_copy = work / f"{src.stem}_qc.json"
        shutil.copy2(qc_json, qc_copy)
    else:
        qc_copy = None
    files = [str(p) for p in (vi_srt, en_srt, qc_copy) if p and p.exists()]
    return str(produced), qc, _read(en_srt), _read(vi_srt), files


# ── sample tab ─────────────────────────────────────────────────────────────

def _samples() -> list[dict]:
    """Each sample is examples/<name>_en.mp4 + <name>_vi.mp4 (+ optional _qc.json)."""
    items = []
    for en in sorted(EXAMPLES.glob("*_en.mp4")):
        name = en.name[: -len("_en.mp4")]
        vi = EXAMPLES / f"{name}_vi.mp4"
        if not vi.exists():
            continue
        qc_path = EXAMPLES / f"{name}_qc.json"
        qc = json.loads(qc_path.read_text(encoding="utf-8")) if qc_path.exists() else {}
        items.append({"name": name, "en": str(en), "vi": str(vi), "qc": qc})
    return items


def _sample_caption(qc: dict) -> str:
    if not qc:
        return ""
    return (f"QC **{qc.get('verdict', '?').upper()}** · "
            f"fit {qc.get('fit_rate', 0):.0%} · "
            f"{qc.get('total_segments', '?')} câu · "
            f"{qc.get('speakers', '?')} người nói · "
            f"drift {qc.get('cumulative_drift_s', 0):.1f}s")


# ── UI ─────────────────────────────────────────────────────────────────────

INTRO = """
# 🎬 AI Video Dubbing: English → Tiếng Việt

Pipeline lồng tiếng tự động: **VAD → Whisper ASR → diarization → dịch theo ngữ cảnh
(có bảng xưng hô theo cặp người nói) → VieNeu-TTS → khớp thời lượng 7 bước → mix EBU R128 → mux `-c:v copy`**.

[GitHub](https://github.com/loichoi18/AI-Dubber) · Ba Dung Luong · UTS Bachelor of AI
"""

LIVE_NOTE = f"""
Bản live chạy trên **CPU miễn phí**, nên dùng cấu hình nhẹ hơn bản gốc
(Whisper `small`, diarization spectral, không forced alignment).
Giới hạn **{MAX_SECONDS} giây** mỗi video, thường mất 2-5 phút.
Kết quả chất lượng đầy đủ (chạy trên RTX 4050) nằm ở tab *Kết quả mẫu*.
"""

with gr.Blocks(title="AI Dubbing EN → VI") as demo:
    gr.Markdown(INTRO)

    with gr.Tab("Kết quả mẫu"):
        samples = _samples()
        if not samples:
            gr.Markdown("_Chưa có video mẫu. Thêm `examples/<tên>_en.mp4` và "
                        "`examples/<tên>_vi.mp4` rồi upload lại Space._")
        for s in samples:
            gr.Markdown(f"#### {s['name'].replace('_', ' ').title()}")
            with gr.Row():
                gr.Video(s["en"], label="Bản gốc (English)", interactive=False)
                gr.Video(s["vi"], label="Bản lồng tiếng (Tiếng Việt)", interactive=False)
            cap = _sample_caption(s["qc"])
            if cap:
                gr.Markdown(cap)

    with gr.Tab("Thử trực tiếp"):
        gr.Markdown(LIVE_NOTE)
        with gr.Row():
            with gr.Column():
                inp = gr.Video(label="Video tiếng Anh", sources=["upload"])
                # Size is capped at launch (max_file_size); type is checked by ffprobe.
                keep_music = gr.Checkbox(
                    label="Giữ nhạc nền (chạy Demucs, chậm hơn khoảng 1-2 phút)",
                    value=False)
                speakers = gr.Radio(["Tự động", "1", "2", "3"], value="Tự động",
                                    label="Số người nói")
                btn = gr.Button("Lồng tiếng", variant="primary")
            with gr.Column():
                out_video = gr.Video(label="Kết quả")
                qc_md = gr.Markdown()
        with gr.Row():
            en_txt = gr.Textbox(label="Phụ đề tiếng Anh (ASR)", lines=8)
            vi_txt = gr.Textbox(label="Phụ đề tiếng Việt (bản dịch)", lines=8)
        srt_files = gr.File(label="Tải phụ đề .srt và báo cáo QC", file_count="multiple")

        btn.click(dub, [inp, keep_music, speakers],
                  [out_video, qc_md, en_txt, vi_txt, srt_files],
                  concurrency_limit=1,
                  api_visibility="private")   # UI only: no scripted calls burning the key

demo.queue(max_size=8)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), max_file_size="100mb")
