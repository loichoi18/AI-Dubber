"""Command-line interface."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from app.config.settings import REPO_ROOT, AppConfig, Secrets
from app.core.errors import DubbingError
from app.core.logging import get_logger
from app.pipeline.runner import Pipeline, RunOptions

app = typer.Typer(
    name="app",
    help="English → Vietnamese AI video dubbing pipeline.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _overrides(**kw) -> dict:
    """Build a nested config override dict from flat CLI flags."""
    out: dict = {}
    mapping = {
        "asr_model": ("asr", "model"),
        "asr_engine": ("asr", "engine"),
        "device": ("asr", "device"),
        "tts_provider": ("tts", "provider"),
        "translation_provider": ("translation", "provider"),
        "translation_model": ("translation", "model"),
        "min_speakers": ("diarization", "min_speakers"),
        "max_speakers": ("diarization", "max_speakers"),
        "diarization_engine": ("diarization", "engine"),
        "separation": ("separation", "mode"),
        "work_dir": ("runtime", "work_dir"),
        "emit_subtitles": ("runtime", "emit_subtitles"),
        "output_format": ("media", "output_format"),
        "allow_reencode": ("media", "allow_video_reencode"),
        "vi_syllable_rate": ("timing", "vi_syllable_rate"),
    }
    for key, value in kw.items():
        if value is None:
            continue
        section, field = mapping[key]
        out.setdefault(section, {})[field] = value
    return out


def _load(config: Optional[Path], **kw) -> tuple[AppConfig, Secrets]:
    cfg = AppConfig.load(config, _overrides(**kw))
    return cfg, Secrets()


def _fail(e: DubbingError) -> None:
    console.print(f"[bold red]{e.render()}[/bold red]")
    raise typer.Exit(code=1)


# ═══════════════════════════════════════════════════════════════ dub ════════

@app.command()
def dub(
    input: Path = typer.Argument(..., help="Input video (any common container)."),
    output: Optional[Path] = typer.Option(None, "--output", "-o",
                                          help="Output video path."),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    job_id: Optional[str] = typer.Option(None, "--job-id",
                                         help="Resume an existing job."),
    transcript: Optional[Path] = typer.Option(
        None, "--transcript", help="Use an existing SRT/VTT instead of running ASR."),
    reference_translation: Optional[Path] = typer.Option(
        None, "--reference-translation",
        help="Reference Vietnamese SRT, for use with --translation-provider passthrough."),
    audio_stream: Optional[int] = typer.Option(
        None, "--audio-stream", help="Override multi-stream audio selection."),
    asr_model: Optional[str] = typer.Option(None, "--asr-model"),
    asr_engine: Optional[str] = typer.Option(None, "--asr-engine"),
    device: Optional[str] = typer.Option(None, "--device",
                                         help="auto | cuda | cpu"),
    tts_provider: Optional[str] = typer.Option(
        None, "--tts",
        help="vieneu (local, free) | gemini (free tier) | google | elevenlabs | espeak"),
    translation_provider: Optional[str] = typer.Option(
        None, "--translator", help="gemini | anthropic | openai | passthrough"),
    translation_model: Optional[str] = typer.Option(None, "--translation-model"),
    min_speakers: Optional[int] = typer.Option(None, "--min-speakers"),
    max_speakers: Optional[int] = typer.Option(None, "--max-speakers"),
    diarization_engine: Optional[str] = typer.Option(
        None, "--diarization", help="pyannote | spectral"),
    separation: Optional[str] = typer.Option(
        None, "--separation", help="auto | force | skip"),
    work_dir: Optional[str] = typer.Option(None, "--work-dir"),
    emit_subtitles: bool = typer.Option(False, "--emit-subtitles"),
    allow_reencode: bool = typer.Option(
        False, "--allow-reencode",
        help="Permit video re-encoding when the codec cannot be copied."),
    vi_syllable_rate: Optional[float] = typer.Option(
        None, "--syllable-rate", help="Calibrated Vietnamese syllables/second."),
    force_stage: list[str] = typer.Option([], "--force-stage",
                                          help="Re-run a stage, e.g. S12."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="Estimate cost and runtime only."),
    stop_after: Optional[str] = typer.Option(
        None, "--stop-after", help="Stop after a phase, e.g. 'qc'."),
) -> None:
    """Dub an English video into Vietnamese."""
    try:
        cfg, secrets = _load(
            config, asr_model=asr_model, asr_engine=asr_engine, device=device,
            tts_provider=tts_provider,
            translation_provider=translation_provider,
            translation_model=translation_model,
            min_speakers=min_speakers, max_speakers=max_speakers,
            diarization_engine=diarization_engine, separation=separation,
            work_dir=work_dir,
            emit_subtitles=True if emit_subtitles else None,
            allow_reencode=True if allow_reencode else None,
            vi_syllable_rate=vi_syllable_rate,
        )
        out = output or input.with_name(
            f"{input.stem}_vi.{cfg.media.output_format}")
        opts = RunOptions(
            input_path=input, output_path=out, job_id=job_id,
            audio_stream=audio_stream,
            transcript=str(transcript) if transcript else None,
            reference_translation=(str(reference_translation)
                                   if reference_translation else None),
            force_stages=tuple(force_stage), dry_run=dry_run,
            stop_after=stop_after,
        )
        pipeline = Pipeline(cfg, secrets, opts)
        job, report, produced = pipeline.run()

        console.print(pipeline.log.summary())
        console.print(report.render())
        if produced:
            console.print(f"[bold green]Output:[/bold green] {produced}")
            console.print(f"[dim]Job artifacts: {pipeline.ck.root}[/dim]")
        if report.verdict == "fail":
            raise typer.Exit(code=2)
    except DubbingError as e:
        _fail(e)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted. Re-run with --job-id to "
                      "resume from the last completed stage.[/yellow]")
        raise typer.Exit(code=130)


# ═══════════════════════════════════════════════════════════ inspect ════════

@app.command()
def inspect(
    input: Path = typer.Argument(..., help="Media file to inspect."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Inspect a media file: container, codecs, streams, and dubbing support."""
    from app.media.ffmpeg import build_info
    from app.media.probe import probe
    try:
        media = probe(input)
    except DubbingError as e:
        _fail(e)
        return

    if as_json:
        console.print_json(json.dumps(media.summary()))
        return

    t = Table(title=f"{input.name}", show_header=False, box=None)
    for k, v in media.summary().items():
        t.add_row(f"[cyan]{k}[/cyan]", str(v))
    console.print(t)

    if len(media.audio_streams) > 1:
        st = Table(title="Audio streams", box=None)
        for col in ("index", "codec", "rate", "ch", "lang", "default", "chosen"):
            st.add_column(col)
        for a in media.audio_streams:
            st.add_row(str(a.index), a.codec, str(a.sample_rate),
                       str(a.channels), a.language or "-",
                       "yes" if a.is_default else "",
                       "◄" if a.index == media.selected_audio_index else "")
        console.print(st)
        console.print(f"[dim]selected because: "
                      f"{media.selected_audio_reason}[/dim]")

    info = build_info()
    console.print(f"\n[dim]FFmpeg {info.get('version')} "
                  f"({info.get('licence')} build) · "
                  f"rubberband={info.get('has_rubberband')}[/dim]")
    console.print("[green]This file can be dubbed.[/green]")


# ════════════════════════════════════════════════════════ transcribe ════════

@app.command()
def transcribe(
    input: Path = typer.Argument(...),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    output: Optional[Path] = typer.Option(None, "--output", "-o",
                                          help="Write an SRT here."),
    device: Optional[str] = typer.Option(None, "--device"),
    asr_model: Optional[str] = typer.Option(None, "--asr-model"),
) -> None:
    """Transcribe and diarize only — stop before translation."""
    try:
        cfg, secrets = _load(config, device=device, asr_model=asr_model)
        opts = RunOptions(input_path=input,
                          output_path=input.with_name(f"{input.stem}_vi.mp4"),
                          stop_after="qc")
        pipeline = Pipeline(cfg, secrets, opts)
        job, _, _ = pipeline.run()
    except DubbingError as e:
        _fail(e)
        return

    for s in job.segments:
        console.print(f"[dim]{s.start:7.2f}[/dim] [cyan]{s.speaker}[/cyan] "
                      f"{s.text_en_raw}")
    if output:
        from app.qc.report import emit_srt
        emit_srt(job.segments, output, "text_en_raw")
        console.print(f"\n[green]Wrote {output}[/green]")


# ═══════════════════════════════════════════════════════════ status ═════════

@app.command()
def status(
    job_id: str = typer.Argument(..., help="Job id."),
    work_dir: str = typer.Option("work", "--work-dir"),
) -> None:
    """Show per-stage checkpoint status for a job."""
    from app.core.checkpoint import CheckpointManager
    ck = CheckpointManager(work_dir, job_id)
    if not ck.stages:
        console.print(f"[yellow]No recorded stages for job {job_id}[/yellow]")
        return
    t = Table(title=f"job {job_id}")
    for col in ("stage", "status", "artifact", "duration", "completed"):
        t.add_column(col)
    for row in ck.status_table():
        colour = {"completed": "green", "failed": "red"}.get(row["status"], "yellow")
        t.add_row(row["stage_id"], f"[{colour}]{row['status']}[/{colour}]",
                  row["artifact"] or "-", f"{row['duration_s']:.1f}s",
                  row["completed_at"] or "-")
    console.print(t)


@app.command()
def resume(
    job_id: str = typer.Argument(...),
    input: Path = typer.Option(..., "--input", "-i"),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    work_dir: Optional[str] = typer.Option(None, "--work-dir"),
) -> None:
    """Resume a job from its last completed stage."""
    dub(input=input, output=output, config=config, job_id=job_id,
        work_dir=work_dir, transcript=None, reference_translation=None,
        audio_stream=None, asr_model=None, asr_engine=None, device=None,
        tts_provider=None, translation_provider=None, translation_model=None,
        min_speakers=None, max_speakers=None, diarization_engine=None,
        separation=None, emit_subtitles=False, allow_reencode=False,
        vi_syllable_rate=None, force_stage=[], dry_run=False, stop_after=None)


@app.command()
def speakers(
    job_id: str = typer.Argument(...),
    work_dir: str = typer.Option("work", "--work-dir"),
) -> None:
    """Print a job's speaker table — edit speakers.json to fix pronouns."""
    from app.core.checkpoint import CheckpointManager
    from app.core.models import SpeakerTable
    ck = CheckpointManager(work_dir, job_id)
    try:
        table = ck.load_model("09_speakers.json", SpeakerTable)
    except DubbingError as e:
        _fail(e)
        return

    st = Table(title="Speakers")
    for col in ("id", "gender", "conf", "F0", "role", "speech"):
        st.add_column(col)
    for s in table.speakers:
        st.add_row(s.id, s.inferred_gender.value, f"{s.gender_confidence:.2f}",
                   f"{s.mean_f0_hz:.0f}Hz" if s.mean_f0_hz else "-",
                   s.role or "-", f"{s.total_speech_s:.1f}s")
    console.print(st)

    rt = Table(title="Directional relationships (Vietnamese pronouns)")
    for col in ("from → to", "I", "you", "register", "particle", "conf"):
        rt.add_column(col)
    for r in table.relationships:
        colour = "red" if r.confidence < 0.5 else "white"
        rt.add_row(f"{r.from_speaker} → {r.to_speaker}", r.self_pronoun,
                   r.address_pronoun, r.tone_register,
                   r.sentence_final_particle or "-",
                   f"[{colour}]{r.confidence:.2f}[/{colour}]")
    console.print(rt)
    console.print(f"\n[dim]Edit {ck.path('09_speakers.json')} then re-run; "
                  f"ASR and diarization checkpoints are preserved.[/dim]")


@app.command()
def qc(
    job_id: str = typer.Argument(...),
    work_dir: str = typer.Option("work", "--work-dir"),
) -> None:
    """Show the quality report for a job."""
    from app.core.checkpoint import CheckpointManager
    from app.qc.report import QCReport
    ck = CheckpointManager(work_dir, job_id)
    try:
        console.print(ck.load_model("14_qc_report.json", QCReport).render())
    except DubbingError as e:
        _fail(e)


@app.command()
def voices(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    provider: Optional[str] = typer.Option(None, "--tts"),
) -> None:
    """List the Vietnamese voices available from the configured TTS engine."""
    try:
        cfg, secrets = _load(config, tts_provider=provider)
        from app.tts.engines import build_tts
        engine = build_tts(cfg.tts, secrets)
        pool = engine.list_voices()
    except DubbingError as e:
        _fail(e)
        return
    t = Table(title=f"{engine.name} — Vietnamese voices ({len(pool)})")
    for col in ("id", "gender", "pitch", "region", "label"):
        t.add_column(col)
    for v in pool:
        t.add_row(v.id, v.gender.value, v.pitch_band, v.region or "-",
                  v.label or "-")
    console.print(t)


@app.command()
def doctor(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Check the environment: FFmpeg, GPU, credentials, optional engines."""
    from app.media.ffmpeg import build_info
    from app.utils.gpu import device_report

    cfg, secrets = _load(config)
    t = Table(title="Environment", box=None)
    t.add_column("check"); t.add_column("status")

    info = build_info()
    if info.get("available"):
        t.add_row("ffmpeg", f"[green]{info['version']}[/green] "
                            f"({info['licence']} build)")
        t.add_row("  rubberband", "[green]yes[/green]" if info["has_rubberband"]
                  else "[yellow]no — atempo will be used[/yellow]")
        if info.get("nonfree"):
            t.add_row("  licence", "[red]non-free build: not redistributable[/red]")
    else:
        t.add_row("ffmpeg", "[red]NOT FOUND — install FFmpeg[/red]")

    dev = device_report()
    if dev.get("cuda"):
        t.add_row("gpu", f"[green]{dev.get('name','CUDA')} — "
                         f"{dev.get('total_vram_gb','?')} GB[/green]")
    elif dev.get("torch"):
        t.add_row("gpu", "[yellow]no CUDA — CPU only (much slower)[/yellow]")
    else:
        t.add_row("gpu", "[yellow]torch not installed[/yellow]")

    for label, module in (("faster-whisper", "faster_whisper"),
                          ("whisperx", "whisperx"),
                          ("pyannote.audio", "pyannote.audio"),
                          ("demucs", "demucs"),
                          ("webrtcvad", "webrtcvad")):
        try:
            __import__(module)
            t.add_row(label, "[green]installed[/green]")
        except ImportError:
            t.add_row(label, "[yellow]missing[/yellow]")

    import shutil as _sh
    t.add_row("espeak-ng", "[green]installed[/green]"
              if _sh.which("espeak-ng") else "[yellow]missing[/yellow]")

    for name, value in secrets.redacted().items():
        t.add_row(f"secret: {name}",
                  "[green]set[/green]" if value else "[dim]unset[/dim]")

    console.print(t)
    console.print(f"\n[dim]work dir: {Path(cfg.runtime.work_dir).resolve()}[/dim]")
    if "OneDrive" in str(Path(cfg.runtime.work_dir).resolve()):
        console.print("[yellow]Warning: the work directory is inside OneDrive. "
                      "Each hour of video generates several GB of intermediates "
                      "that will all sync. Move it elsewhere.[/yellow]")


def main() -> None:
    try:
        app()
    except DubbingError as e:
        console.print(f"[bold red]{e.render()}[/bold red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
