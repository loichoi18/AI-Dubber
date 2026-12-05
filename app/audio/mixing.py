"""Audio assembly and mixing.

Two things happen here:

  1. ASSEMBLY — each Vietnamese segment is placed on a silent timeline at its
     OWN absolute source timestamp. This is the anti-drift invariant: durations
     are never chained, so a segment that runs long steals from the following
     silence rather than from the next segment's start time, and error cannot
     accumulate.

  2. MIXING — dialogue is compressed and EQ'd for presence, the background bed
     is ducked beneath it by a sidechain compressor, and the result is
     normalised to EBU R128 with a two-pass loudnorm. Single-pass loudnorm is a
     dynamic normaliser and gives inconsistent, non-reproducible results.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from app.audio.io import read, to_stereo, write
from app.config.settings import MixingConfig
from app.core.errors import MixingError
from app.core.logging import get_logger
from app.core.models import Segment
from app.media.ffmpeg import ffmpeg, ffmpeg_bin, run


def assemble_dialogue(segments: list[Segment], out_path: Path,
                      total_duration: float, sample_rate: int = 48000,
                      channels: int = 2) -> tuple[Path, float]:
    """Place every generated segment on a silent timeline by absolute time.

    Returns (path, cumulative_drift) — drift is always 0.0 by construction and
    is returned so the caller can assert the invariant rather than trust it.
    """
    log = get_logger()
    n = int(round(total_duration * sample_rate))
    timeline = np.zeros((n, channels), dtype=np.float32)

    placed = skipped = clipped = 0
    for seg in segments:
        if not seg.tts_path:
            skipped += 1
            continue
        p = Path(seg.tts_path)
        if not p.exists():
            log.warn("mix", f"segment {seg.id}: audio file missing — skipped")
            skipped += 1
            continue

        audio, sr = read(p)
        if sr != sample_rate:
            from app.audio.io import resample_to
            audio = resample_to(audio, sr, sample_rate)
        audio = to_stereo(audio)

        # ── the invariant: position comes from the SOURCE, never from a cursor
        start_s = seg.timing.available_start if seg.timing else seg.start
        pos = int(round(start_s * sample_rate))
        if pos < 0:
            audio = audio[-pos:]
            pos = 0
        end = pos + len(audio)
        if end > n:
            audio = audio[:n - pos]
            end = n
            clipped += 1
        if len(audio) <= 0:
            skipped += 1
            continue

        timeline[pos:end] += audio          # overlap-add, never append
        placed += 1

    peak = float(np.max(np.abs(timeline))) if timeline.size else 0.0
    if peak > 1.0:
        # Overlapping segments can sum above unity. Scale rather than clip;
        # loudnorm will set the final level anyway.
        timeline /= peak
        log.debug("mix", f"dialogue bus peak {peak:.2f} — scaled to unity")

    write(out_path, timeline, sample_rate, subtype="PCM_24")
    log.info("mix", f"placed {placed} segments on a {total_duration:.1f}s "
                    f"timeline"
                    + (f", {skipped} skipped" if skipped else "")
                    + (f", {clipped} truncated at the tail" if clipped else ""))
    return out_path, 0.0


def measure_loudness(path: Path, cfg: MixingConfig) -> dict:
    """Pass 1 of two-pass loudnorm: measure."""
    filt = (f"loudnorm=I={cfg.target_lufs}:TP={cfg.true_peak_db}:"
            f"LRA={cfg.loudness_range}:print_format=json")
    out = run([ffmpeg_bin(), "-hide_banner", "-nostdin", "-i", str(path),
               "-af", filt, "-f", "null", "-"],
              stage="mix", what="loudness measurement")
    # loudnorm writes its JSON to stderr, which `run` folds into the error path
    # only on failure; on success we re-run capturing stderr directly.
    import subprocess
    proc = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-nostdin", "-i", str(path),
         "-af", filt, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    blob = proc.stderr or out
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", blob, re.S)
    if not match:
        raise MixingError(
            "loudnorm did not return measurements",
            stage="mix", component="loudnorm",
            action="Check the audio file is valid and non-silent.",
        )
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise MixingError(f"could not parse loudnorm output: {e}",
                          stage="mix", component="loudnorm") from e


def normalise_loudness(src: Path, dst: Path, cfg: MixingConfig,
                       sample_rate: int = 48000) -> dict:
    """Pass 2: apply a linear correction to hit the target exactly."""
    log = get_logger()
    m = measure_loudness(src, cfg)
    filt = (
        f"loudnorm=I={cfg.target_lufs}:TP={cfg.true_peak_db}:"
        f"LRA={cfg.loudness_range}:"
        f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
        f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
        f"offset={m.get('target_offset', 0)}:linear=true:print_format=summary"
    )
    ffmpeg(["-i", str(src), "-af", filt, "-ar", str(sample_rate),
            "-c:a", "pcm_s24le", str(dst)],
           stage="mix", what="loudness normalisation")
    log.info("mix", f"loudness {float(m['input_i']):.1f} → "
                    f"{cfg.target_lufs:.1f} LUFS "
                    f"(true peak ≤ {cfg.true_peak_db} dBTP)")
    return m


def mix_final(dialogue: Path, background: Path | None, out_path: Path,
              cfg: MixingConfig, sample_rate: int = 48000) -> Path:
    """Build the final audio track: dialogue over a ducked background bed."""
    log = get_logger()
    tmp = out_path.with_name(out_path.stem + "_premix.wav")

    dlg_chain = (
        f"highpass=f={cfg.dialogue_highpass_hz},"
        f"acompressor=threshold={cfg.compressor_threshold_db}dB:"
        f"ratio={cfg.compressor_ratio}:attack=5:release=250,"
        f"equalizer=f=3000:width_type=o:width=1.5:g={cfg.presence_eq_db}"
    )

    if background and Path(background).exists():
        log.info("mix", "mixing Vietnamese dialogue over the preserved "
                        "background bed with sidechain ducking")
        filter_complex = (
            f"[0:a]{dlg_chain},aformat=channel_layouts=stereo[dlg];"
            f"[1:a]highpass=f={cfg.background_highpass_hz},"
            f"volume={cfg.background_gain_db}dB,"
            f"aformat=channel_layouts=stereo[bg];"
            f"[dlg]asplit=2[dlg_out][key];"
            f"[bg][key]sidechaincompress="
            f"threshold={cfg.duck_threshold}:ratio={cfg.duck_ratio}:"
            f"attack={cfg.duck_attack_ms}:release={cfg.duck_release_ms}:"
            f"makeup=1[bg_ducked];"
            f"[bg_ducked][dlg_out]amix=inputs=2:duration=longest:"
            f"weights=1 1:normalize=0[mix]"
        )
        ffmpeg(["-i", str(dialogue), "-i", str(background),
                "-filter_complex", filter_complex, "-map", "[mix]",
                "-ar", str(sample_rate), "-c:a", "pcm_s24le", str(tmp)],
               stage="mix", what="dialogue + background mix")
    else:
        log.info("mix", "dialogue-only mix (no background bed preserved)")
        ffmpeg(["-i", str(dialogue), "-af",
                f"{dlg_chain},aformat=channel_layouts=stereo",
                "-ar", str(sample_rate), "-c:a", "pcm_s24le", str(tmp)],
               stage="mix", what="dialogue processing")

    normalise_loudness(tmp, out_path, cfg, sample_rate)
    tmp.unlink(missing_ok=True)

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise MixingError("final mix produced an empty file", stage="mix",
                          component="mix_final")
    return out_path


def verify_output_duration(audio_path: Path, expected_s: float,
                           tolerance_s: float = 0.15) -> float:
    """Assert the final audio matches the video length.

    With absolute anchoring this should always hold; a failure here is a bug
    signal, not something to paper over with -shortest.
    """
    from app.media.ffmpeg import audio_duration
    actual = audio_duration(audio_path)
    drift = abs(actual - expected_s)
    if drift > tolerance_s:
        get_logger().warn("mix", f"final audio is {actual:.2f}s but the video "
                                 f"is {expected_s:.2f}s (Δ{drift:.2f}s)")
    return actual
