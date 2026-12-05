"""Pipeline orchestration.

Every stage is a pure function of (inputs, config) → artifact, with a checkpoint
between each. That is what makes the requirement "if translation fails, do not
rerun ASR" fall out for free rather than needing special handling — and what
keeps only one heavy model resident at a time on a 6 GB GPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from app.alignment.align import ProportionalAligner, build_aligner
from app.asr.base import ASRResult
from app.asr.factory import build_asr
from app.audio.mixing import (assemble_dialogue, mix_final,
                              verify_output_duration)
from app.audio.separation import decide_and_separate
from app.config.settings import REPO_ROOT, AppConfig, Secrets
from app.core.checkpoint import CheckpointManager
from app.core.errors import DubbingError, EngineUnavailableError
from app.core.logging import get_logger
from app.core.models import (DubbingJob, MediaInfo, QCFlag, SceneContext,
                             SeparationDecision, SeparationOption, Segment,
                             SpeakerTable, StageProvenance, VoiceMap)
from app.diarization.base import DiarizationResult
from app.diarization.engines import build_diarizer
from app.media.extract import extract_audio
from app.media.mux import mux
from app.media.probe import probe, select_audio_stream
from app.pipeline.merge import merge_transcript, normalise_text
from app.qc.report import (QCReport, build_report, emit_srt,
                           update_job_metrics, write_report)
from app.timing.budget import target_syllables
from app.timing.fitter import DurationFitter, compute_neighbours
from app.translation.translator import build_translator
from app.tts.engines import build_tts
from app.vad.base import VADResult
from app.vad.engines import build_vad
from app.voices.assign import assign_voices


@dataclass
class RunOptions:
    input_path: Path
    output_path: Path
    job_id: str | None = None
    audio_stream: int | None = None
    transcript: str | None = None
    reference_translation: str | None = None
    force_stages: tuple[str, ...] = ()
    dry_run: bool = False
    stop_after: str | None = None


# Artifact names, in pipeline order.
A_MEDIA = "01_media.json"
A_SEPARATION = "03_separation/decision.json"
A_VAD = "04_vad.json"
A_ASR = "05_asr.json"
A_ALIGNED = "06_aligned.json"
A_DIARIZATION = "07_diarization.json"
A_TRANSCRIPT = "08_transcript.json"
A_CONTEXT = "09_context.json"
A_SPEAKERS = "09_speakers.json"
A_TRANSLATION = "10_translation.json"
A_VOICEMAP = "11_voice_map.json"
A_TIMING = "13_timing.json"
A_QC = "14_qc_report.json"


class Pipeline:
    def __init__(self, cfg: AppConfig, secrets: Secrets,
                 opts: RunOptions) -> None:
        self.cfg = cfg
        self.secrets = secrets
        self.opts = opts
        self.job_id = opts.job_id or self._make_job_id(opts.input_path)
        self.ck = CheckpointManager(cfg.runtime.work_dir, self.job_id)
        self.ck.force(*opts.force_stages)
        self.log = get_logger(self.ck.path("run.jsonl"))
        self.provenance: list[StageProvenance] = []

    @staticmethod
    def _make_job_id(path: Path) -> str:
        from app.utils.hashing import hash_text
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return f"{stamp}-{hash_text(str(path.resolve()))[:6]}"

    # ── helper: run a stage with checkpointing ──
    def _stage(self, stage_id: str, artifact: str, model_cls,
               inputs, config_section, fn):
        """Run `fn` unless a valid checkpoint already exists."""
        ihash = self.ck.hash_inputs(*inputs)
        chash = self.ck.hash_config(config_section)
        if not self.ck.should_run(stage_id, ihash, chash):
            self.log.info(stage_id, f"cached — loading {artifact}")
            return self.ck.load_model(artifact, model_cls), True
        started = time.monotonic()
        try:
            result = fn()
        except DubbingError as e:
            self.ck.mark_failed(stage_id, e.render())
            raise
        self.ck.save_model(artifact, result)
        self.ck.record(stage_id, input_hash=ihash, config_hash=chash,
                       artifact=artifact, duration_s=time.monotonic() - started)
        return result, False

    def _prov(self, stage_id: str, tool: str, **kw) -> None:
        self.provenance.append(StageProvenance(stage_id=stage_id, tool=tool, **kw))

    # ═══════════════════════════════════════════════════════════ run ════════

    def run(self) -> tuple[DubbingJob, QCReport, Path | None]:
        cfg, opts = self.cfg, self.opts
        self.log.info("pipeline", f"job {self.job_id} — {opts.input_path.name}")

        # ── S1 media ──
        with self.log.stage("media", "inspecting input..."):
            media, cached = self._stage(
                "S1", A_MEDIA, MediaInfo, [opts.input_path], cfg.media,
                lambda: self._probe_media())
            self._prov("S1", "ffprobe")

        if opts.dry_run:
            return self._dry_run(media)

        # ── S2 audio extraction ──
        with self.log.stage("media", "extracting audio..."):
            audio_dir = self.ck.dir("02_audio")
            analysis = audio_dir / "analysis.wav"
            master = audio_dir / "master.wav"
            if not (analysis.exists() and master.exists()):
                analysis, master = extract_audio(media, audio_dir, cfg.media)
            else:
                self.log.info("media", "cached — reusing extracted audio")

        # ── S3/S4 separation ──
        with self.log.stage("separation", "probing background content..."):
            separation, _ = self._stage(
                "S3", A_SEPARATION, SeparationDecision, [master], cfg.separation,
                lambda: decide_and_separate(master, self.ck.dir("03_separation"),
                                            cfg.separation))
            self._prov("S3", "demucs", model=cfg.separation.model)

        # Speech source: the separated vocals stem is a cleaner ASR input than
        # the raw mix whenever the source has music or effects.
        speech_source = analysis
        if separation.option == SeparationOption.C_SEPARATE_REMIX and \
                separation.vocals_path:
            speech_source = self._downmix_for_analysis(Path(separation.vocals_path))

        # ── S6 VAD ──
        with self.log.stage("vad", "detecting speech regions...") as m:
            vad_result, _ = self._stage(
                "S6", A_VAD, VADResult, [speech_source], cfg.vad,
                lambda: build_vad(cfg.vad).detect(speech_source))
            m.items = len(vad_result.regions)
            m.extra["speech_ratio"] = round(vad_result.speech_ratio, 3)
            self._prov("S6", vad_result.engine)
        self.log.info("vad", f"speech occupies {vad_result.speech_ratio:.0%} "
                             f"of the timeline")

        # ── S7 ASR (heavy model: loaded and released) ──
        with self.log.stage("asr", "transcribing English...") as m:
            if opts.transcript:
                cfg.asr.transcript_path = opts.transcript
            asr_result, _ = self._stage(
                "S7", A_ASR, ASRResult, [speech_source, opts.transcript], cfg.asr,
                lambda: build_asr(cfg.asr).transcribe(speech_source))
            m.items = len(asr_result.segments)
            self._prov("S7", asr_result.engine, model=asr_result.model,
                       device=asr_result.device,
                       compute_type=cfg.asr.compute_type)

        # ── S8 alignment (heavy model: loaded and released) ──
        with self.log.stage("alignment", "computing word timestamps..."):
            aligned, _ = self._stage(
                "S8", A_ALIGNED, ASRResult, [asr_result, speech_source],
                cfg.alignment, lambda: self._align(asr_result, speech_source))
            self._prov("S8", "whisperx" if cfg.alignment.enabled else "proportional")

        # ── S9 diarization (heavy model: loaded and released) ──
        with self.log.stage("diarization", "identifying speakers...") as m:
            diar, _ = self._stage(
                "S9", A_DIARIZATION, DiarizationResult, [speech_source],
                cfg.diarization, lambda: self._diarize(speech_source))
            m.items = diar.num_speakers
            m.extra["turns"] = len(diar.turns)
            self._prov("S9", diar.engine, model=cfg.diarization.model)

        # ── S10 merge ──
        with self.log.stage("transcript", "merging speakers with transcript..."):
            segments = merge_transcript(aligned, diar, vad_result)
            segments = normalise_text(segments)
            self.ck.save_model(A_TRANSCRIPT,
                               _SegmentList(segments=segments))
            self.log.info("transcript",
                          f"{len(segments)} segments across "
                          f"{len({s.speaker for s in segments})} speakers")

        # ── S11 context pre-pass ──
        translator = build_translator(cfg.translation, self.secrets,
                                      opts.reference_translation)
        with self.log.stage("context", "inferring scene and speaker relations..."):
            if self.ck.exists(A_SPEAKERS) and self.ck.exists(A_CONTEXT) and \
                    "S11" not in self.ck.forced:
                context = self.ck.load_model(A_CONTEXT, SceneContext)
                table = self.ck.load_model(A_SPEAKERS, SpeakerTable)
                self.log.info("context", "cached — using existing "
                                         "speakers.json (edit it to change "
                                         "pronouns, then rerun)")
            else:
                if cfg.translation.context_prepass:
                    context, table = translator.build_context(segments)
                else:
                    from app.translation.translator import _default_context
                    context, table = _default_context(
                        sorted({s.speaker for s in segments}))
                self.ck.save_model(A_CONTEXT, context)
                self.ck.save_model(A_SPEAKERS, table)

        # ── S12/S13 translation + Vietnamese adaptation ──
        with self.log.stage("translation", "translating into Vietnamese...") as m:
            ihash = self.ck.hash_inputs(segments, table, context)
            chash = self.ck.hash_config(cfg.translation)
            if not self.ck.should_run("S12", ihash, chash) and \
                    self.ck.exists(A_TRANSLATION):
                segments = self.ck.load_model(A_TRANSLATION,
                                              _SegmentList).segments
                self.log.info("translation", "cached — loading translation.json")
            else:
                started = time.monotonic()
                for s in segments:
                    s.addressee = s.addressee or _other_speaker(s, table)
                segments = translator.translate(segments, context, table,
                                                cfg.timing, metrics=m)
                self.ck.save_model(A_TRANSLATION, _SegmentList(segments=segments))
                self.ck.record("S12", input_hash=ihash, config_hash=chash,
                               artifact=A_TRANSLATION,
                               duration_s=time.monotonic() - started)
            self._prov("S12", translator.name, model=cfg.translation.model)

        # ── S14 voice assignment ──
        tts = build_tts(cfg.tts, self.secrets)
        with self.log.stage("voices", "assigning Vietnamese voices..."):
            if self.ck.exists(A_VOICEMAP) and "S14" not in self.ck.forced:
                voice_map = self.ck.load_model(A_VOICEMAP, VoiceMap)
                if voice_map.engine != tts.name:
                    self.log.info("voices", f"engine changed "
                                            f"({voice_map.engine} → {tts.name}) "
                                            f"— reassigning")
                    voice_map = assign_voices(segments, table, analysis, tts,
                                              cfg.tts, REPO_ROOT)
                    self.ck.save_model(A_VOICEMAP, voice_map)
                else:
                    self.log.info("voices", "cached — using existing voice_map.json")
            else:
                voice_map = assign_voices(segments, table, analysis, tts,
                                          cfg.tts, REPO_ROOT)
                self.ck.save_model(A_VOICEMAP, voice_map)
                self.ck.save_model(A_SPEAKERS, table)   # acoustics were added
            for s in segments:
                a = voice_map.for_speaker(s.speaker)
                if a:
                    s.voice_id = a.voice_id

        # ── S15 TTS + duration fit ──
        with self.log.stage("tts", "synthesising and fitting durations...") as m:
            segments = self._synthesise(segments, tts, translator, table, m)
            self.ck.save_model(A_TIMING, _SegmentList(segments=segments))
            self._prov("S15", tts.name)

        # ── S16 QC ──
        job = DubbingJob(
            job_id=self.job_id, media=media, separation=separation,
            speaker_table=table, context=context, segments=segments,
            voice_map=voice_map, provenance=self.provenance,
        )
        job = update_job_metrics(job)
        with self.log.stage("qc", "validating..."):
            report = build_report(job, cfg.timing)
            write_report(report, self.ck.path(A_QC))
            self.ck.save_model("job.json", job)

        if opts.stop_after == "qc":
            return job, report, None

        # ── S17 mixing ──
        with self.log.stage("mix", "assembling final audio..."):
            dialogue_path = self.ck.path("15_dialogue.wav")
            _, drift = assemble_dialogue(
                segments, dialogue_path, media.duration_s,
                cfg.media.master_sample_rate, cfg.media.master_channels)
            assert abs(drift) < 1e-9, "anti-drift invariant violated"

            background = None
            if separation.option == SeparationOption.C_SEPARATE_REMIX and \
                    separation.background_path:
                background = Path(separation.background_path)

            final_audio = self.ck.path("15_final_audio.wav")
            mix_final(dialogue_path, background, final_audio, cfg.mixing,
                      cfg.media.master_sample_rate)
            verify_output_duration(final_audio, media.duration_s)

        # ── S18 mux ──
        with self.log.stage("video", "building the final video..."):
            out = mux(media, final_audio, opts.output_path, cfg.media)

        if cfg.runtime.emit_subtitles:
            emit_srt(segments, opts.output_path.with_suffix(".vi.srt"), "vi_final")
            emit_srt(segments, opts.output_path.with_suffix(".en.srt"),
                     "text_en_raw")
            self.log.info("pipeline", "wrote Vietnamese and English subtitles")

        if cfg.runtime.cleanup_stems:
            import shutil
            shutil.rmtree(self.ck.path("03_separation") / "stems",
                          ignore_errors=True)

        self.log.info("done", f"{out.name}")
        return job, report, out

    # ── stage implementations ────────────────────────────────────────────────

    def _probe_media(self) -> MediaInfo:
        media = probe(self.opts.input_path)
        if self.opts.audio_stream is not None:
            idx, reason = select_audio_stream(media.audio_streams,
                                              self.opts.audio_stream)
            media.selected_audio_index, media.selected_audio_reason = idx, reason
        return media

    def _downmix_for_analysis(self, vocals: Path) -> Path:
        """Vocals come out of Demucs at 44.1/48 kHz stereo; the analysis chain
        wants 16 kHz mono."""
        out = self.ck.dir("02_audio") / "speech.wav"
        if out.exists():
            return out
        from app.media.ffmpeg import ffmpeg
        ffmpeg(["-i", str(vocals), "-ar", str(self.cfg.media.analysis_sample_rate),
                "-ac", "1", "-c:a", "pcm_s16le", str(out)],
               stage="separation", what="vocals downmix")
        self.log.info("separation", "ASR will read the separated vocals stem")
        return out

    def _align(self, asr: ASRResult, audio: Path) -> ASRResult:
        aligner = build_aligner(self.cfg.alignment)
        if aligner is None:
            self.log.info("alignment", "disabled — using proportional word timing")
            return ProportionalAligner().align(asr, audio)
        try:
            return aligner.align(asr, audio)
        except EngineUnavailableError as e:
            self.log.warn("alignment", f"{e.cause} — falling back to "
                                       f"proportional word timing (less precise)")
            return ProportionalAligner().align(asr, audio)

    def _diarize(self, audio: Path) -> DiarizationResult:
        diarizer = build_diarizer(self.cfg.diarization, self.secrets.get("hf"))
        if diarizer is None:
            return DiarizationResult(engine="disabled", turns=[], num_speakers=1,
                                     quality="low")
        try:
            return diarizer.diarize(audio)
        except EngineUnavailableError as e:
            if self.cfg.diarization.fallback == "none":
                raise
            self.log.warn("diarization", f"{e.cause} — using the spectral "
                                         f"fallback")
            from app.diarization.engines import SpectralDiarizer
            return SpectralDiarizer(self.cfg.diarization).diarize(audio)

    def _synthesise(self, segments: list[Segment], tts, translator,
                    table: SpeakerTable, metrics) -> list[Segment]:
        """Synthesise each segment and fit it to its time budget.

        A single failure regenerates only that segment: existing wav files are
        reused when the text has not changed.
        """
        out_dir = self.ck.dir("12_tts")
        fitter = DurationFitter(tts, self.cfg.timing, translator, table)
        total = len(segments)
        failures = 0

        # Restore prior TTS state so a resume regenerates only what changed.
        # Segments arrive from the translation checkpoint, which carries no
        # audio, so the previous timing artifact is merged back in — keyed on
        # the spoken text, so a re-translated line is correctly resynthesised.
        reused = 0
        if self.ck.exists(A_TIMING) and "S15" not in self.ck.forced:
            try:
                previous = self.ck.load_model(A_TIMING, _SegmentList).segments
                by_id = {p.id: p for p in previous}
                for seg in segments:
                    old = by_id.get(seg.id)
                    if (old and old.tts_path and old.timing
                            and old.voice_id == seg.voice_id
                            and (old.vi_final or "") == (seg.vi_final or "")
                            and Path(old.tts_path).exists()):
                        seg.tts_path = old.tts_path
                        seg.timing = old.timing
                        seg.tts_duration_s = old.tts_duration_s
                        seg.tts_engine = old.tts_engine
                        seg.dropped_nuance = old.dropped_nuance
                        reused += 1
            except DubbingError:
                pass        # a stale artifact is not a reason to fail
        if reused:
            self.log.info("tts", f"reusing {reused}/{total} previously "
                                 f"synthesised segments")

        for i, seg in enumerate(segments):
            nb = compute_neighbours(segments, i, 0.0)
            existing = out_dir / f"seg_{seg.id:04d}.wav"
            if existing.exists() and seg.tts_path and seg.timing and \
                    seg.timing.fitted and "S15" not in self.ck.forced:
                continue
            try:
                fitter.fit(seg, nb, out_dir, metrics=metrics)
            except DubbingError as e:
                failures += 1
                seg.flag(QCFlag.TTS_FAILED)
                self.log.error("tts", f"segment {seg.id} "
                                      f"({seg.speaker}): {e.cause}")
                self.log.info("tts", "continuing — this segment will be silent "
                                     "and is recorded in the QC report")
            if (i + 1) % 10 == 0 or i + 1 == total:
                self.log.info("tts", f"generated segment {i + 1}/{total}")

        metrics.items = total - failures
        metrics.failures = failures
        return segments

    def _dry_run(self, media: MediaInfo):
        """Estimate cost and runtime without doing any work."""
        from app.pipeline.estimate import estimate
        est = estimate(media, self.cfg)
        self.log.info("estimate", "")
        for line in est.render().splitlines():
            self.log.info("estimate", line)
        job = DubbingJob(job_id=self.job_id, media=media)
        return job, QCReport(verdict="pass"), None


# ── helpers ─────────────────────────────────────────────────────────────────

from pydantic import BaseModel  # noqa: E402


class _SegmentList(BaseModel):
    """Wrapper so a plain list of segments can be checkpointed."""
    segments: list[Segment]


def _other_speaker(seg: Segment, table: SpeakerTable) -> str:
    ids = [s.id for s in table.speakers]
    if len(ids) == 2:
        return next((i for i in ids if i != seg.speaker), seg.speaker)
    return next((i for i in ids if i != seg.speaker), seg.speaker)
