# AI Video Dubbing - English → Vietnamese

A production-oriented pipeline that turns an English video into a naturally
dubbed Vietnamese one: transcription, speaker diarization, context-aware
translation, Vietnamese TTS, duration alignment, mixing and muxing - with
checkpointing, structured errors and a quality report at every step.

Each component was picked during a separate research phase (Phase 1). The
reasoning behind the main choices is summarised in §2, §15 and §16.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/loichoi18/AI-Dubber/blob/main/notebooks/AI_Dubber_Colab.ipynb)

**Showcase page:** https://loichoi18.github.io/AI-Dubber/ (before/after samples and design notes)

**Try it:** the Colab notebook runs the full pipeline on a free T4 GPU. You only
need a free Gemini key. See [DEPLOY.md](DEPLOY.md) for how both are published.

---

## 1. Overview

```
Input video (any container)
   ↓  ffprobe-based ingestion - never an extension check
Media inspection → audio extraction (16 kHz analysis + 48 kHz master)
   ↓
Source separation probe → Option A (replace track) or C (separate & remix)
   ↓
VAD → ASR → forced alignment → diarization → speaker-attributed transcript
   ↓
Context pre-pass (synopsis, glossary, DIRECTIONAL pronoun table)
   ↓
Windowed context-aware translation → Vietnamese adaptation → length fitting
   ↓
Speaker → voice assignment → TTS → 7-lever duration fit cascade
   ↓
Quality report → audio assembly (absolute anchoring) → ducking → EBU R128
   ↓
Final mux (-c:v copy - the video bitstream is never re-encoded)
   ↓
output_vi.mp4
```

### Three design decisions worth knowing up front

**Vietnamese has no neutral pronouns.** Every line encodes the relationship
between a specific pair of speakers - age, gender, status, intimacy. Getting it
wrong produces a dub that is *socially* wrong, not merely inelegant. The
pipeline infers a **directional** relationship table once, writes it to
`speakers.json`, and lets you hand-edit it. Editing that file invalidates
translation onward while leaving ASR and diarization checkpoints intact, so a
correction costs seconds rather than hours.

**Timing is fixed in the text before it is fixed in the audio.** Rewriting a
line to be shorter is free; stretching audio always costs quality. The fit
cascade spends the cheap levers first and only reaches for time-stretching
fourth, with a hard cap.

**Drift is structurally impossible, not merely unlikely.** Every segment is
placed at its own absolute source timestamp. Durations are never chained, so a
line that runs long steals from the following silence rather than pushing the
next line later. `cumulative_drift_s` is asserted to be exactly `0.0`.

---

## 2. Architecture

| Stage | Module | Default engine | Artifact |
|---|---|---|---|
| S1 ingest | `app/media/probe.py` | ffprobe | `01_media.json` |
| S2 extract | `app/media/extract.py` | FFmpeg + soxr | `02_audio/` |
| S3/S4 separation | `app/audio/separation.py` | Demucs htdemucs | `03_separation/` |
| S6 VAD | `app/vad/engines.py` | Silero v5 → WebRTC → energy | `04_vad.json` |
| S7 ASR | `app/asr/` | faster-whisper large-v3 `int8_float16` | `05_asr.json` |
| S8 alignment | `app/alignment/align.py` | WhisperX wav2vec2 | `06_aligned.json` |
| S9 diarization | `app/diarization/engines.py` | pyannote 3.1 → spectral | `07_diarization.json` |
| S10 merge | `app/pipeline/merge.py` | - | `08_transcript.json` |
| S11 context | `app/translation/translator.py` | LLM pre-pass | `09_speakers.json` |
| S12 translation | `app/translation/` | Gemini / Claude / GPT | `10_translation.json` |
| S14 voices | `app/voices/assign.py` | F0 + gender matching | `11_voice_map.json` |
| S15 TTS + fit | `app/timing/fitter.py` | VieNeu-TTS (local) | `12_tts/`, `13_timing.json` |
| S16 QC | `app/qc/report.py` | - | `14_qc_report.json` |
| S17 mixing | `app/audio/mixing.py` | FFmpeg sidechain + loudnorm | `15_final_audio.wav` |
| S18 mux | `app/media/mux.py` | FFmpeg `-c:v copy` | `output.mp4` |

Only one heavy model is resident at a time. On a 6 GB card, ASR (~2.9 GB) +
alignment (~1.5 GB) + diarization (~2.5 GB) would OOM if loaded together, so
`app/utils/gpu.py::model_context` guarantees release between stages.

---

## 3. Features

- **Format-agnostic ingestion** - support is decided by ffprobe, never by file
  extension
- **Multi-audio-stream handling** with explicit, logged selection and a
  `--audio-stream` override
- **Automatic Option A/C separation decision** - skips minutes of Demucs on
  talking-head content, preserves the score on everything else
- **Hallucination suppression** - Whisper output falling inside VAD-detected
  silence is discarded
- **Directional Vietnamese pronoun table**, inferred once and hand-editable
- **Windowed translation with overlap** for pronoun and terminology continuity
- **7-lever duration fit cascade** with a hard stretch cap
- **Distinct voice per speaker**, assigned by pitch and gender evidence
- **EBU R128 two-pass loudness** with sidechain ducking
- **Zero video re-encoding** - verified by bitstream hash in the test suite
- **Checkpointing with hash invalidation** - resume from any stage
- **Per-segment TTS recovery** - one failure regenerates one segment
- **Quality report** that fails loudly rather than shipping a silent problem
- **Pluggable engines** throughout - no vendor is hard-wired

---

## 4. Supported input formats

`.mp4` `.mov` `.mkv` `.webm` `.m4v` `.avi` `.flv` `.wmv` `.mpeg` `.mpg`
`.3gp` `.ts` `.m2ts` - plus anything else your FFmpeg build can demux.

All eleven of the above are covered by the format-matrix test with real encoded
fixtures. The output container is independent of the input: an `.mkv` in
produces an `.mp4` out by default.

---

## 5. Installation

### Prerequisites

**FFmpeg 6+** must be on PATH:

```bash
winget install ffmpeg          # Windows
brew install ffmpeg            # macOS
sudo apt install ffmpeg        # Debian/Ubuntu
```

**CUDA 12 + cuDNN 9** for GPU inference (optional but strongly recommended).

### Install

```bash
git clone <your-repo> ai-video-dubbing
cd ai-video-dubbing
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate

# Install torch FIRST, matched to your CUDA version:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

pip install -e ".[all]"
pip install -e ".[local-tts]"   # VieNeu-TTS, the default local voice
cp .env.example .env            # then fill in the keys you need
python -m app doctor            # verify the environment
```

> **Version pinning matters more than usual here.** `whisperx`,
> `pyannote.audio`, `ctranslate2` and `torch` have a history of mutual
> incompatibility. Once you have a working environment, freeze it:
> `pip freeze > requirements.lock`.

---

## 6. Hardware requirements

Sized for an **RTX 4050 Laptop (6 GB VRAM)**, the reference target.

| Component | VRAM | Notes |
|---|---|---|
| faster-whisper large-v3 `int8_float16` | ~2.9 GB | fits 6 GB with headroom |
| WhisperX alignment | ~1.5 GB | loaded after ASR is released |
| pyannote 3.1 | ~2.0–2.5 GB | loaded after alignment is released |
| Demucs `--segment 7` | ~3.0 GB | ~7 GB at default settings |

**RAM:** 16 GB recommended, 8 GB workable with `--separation skip`.
**Disk:** ~2.6 GB of models, plus roughly 5 GB of working files per hour of video.

### Estimated runtime (RTX 4050, hybrid mode)

| Video | With music (Option C) | Talking head (Option A) |
|---|---|---|
| 5 min | ~6 min | ~4 min |
| 30 min | ~35 min | ~25 min |
| 60 min | ~68 min | ~48 min |

CPU-only is roughly 4–6× realtime. These are estimates - run
`python -m app dub INPUT --dry-run` for a per-file projection.

---

## 7. Model setup

```bash
python scripts/download_models.py
```

Downloads Whisper, the wav2vec2 aligner, Silero VAD, Demucs and pyannote, and
verifies your HF token against the gated repos with an actionable message if it
fails.

**pyannote is gated.** Its weights are MIT licensed, but you must click through:

1. Accept https://huggingface.co/pyannote/speaker-diarization-3.1
2. Accept https://huggingface.co/pyannote/segmentation-3.0
3. Create a read token at https://huggingface.co/settings/tokens
4. Put it in `.env` as `HF_TOKEN=hf_...`

Without it the pipeline degrades to the spectral diarizer rather than failing.

---

## 8. API key setup

Copy `.env.example` to `.env`. You need only the keys for the engines you use.
The default setup needs **one key**: `GEMINI_API_KEY` for translation. ASR,
diarization and the default TTS (VieNeu) all run locally.

| Variable | Needed for |
|---|---|
| `GEMINI_API_KEY` | translation (default provider) and `--tts gemini` |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | alternative translation providers |
| `GOOGLE_APPLICATION_CREDENTIALS` | Google Chirp 3 HD TTS (needs billing on file) |
| `ELEVENLABS_API_KEY` | ElevenLabs TTS (premium tier) |
| `HF_TOKEN` | pyannote diarization (free, but gated) |

### Which TTS to pick

| Provider | Runs | Cost | Pace control | Notes |
|---|---|---|---|---|
| `vieneu` (default) | local, CPU/ONNX | free | introspected | Apache 2.0, 48 kHz, North/Central/South voices |
| `gemini` | API | free tier | no | only needs `GEMINI_API_KEY` |
| `google` | API | paid (free quota) | yes | Chirp 3 HD, best timing control |
| `elevenlabs` | API | paid | partial | showcase quality |
| `espeak` | local | free | yes | robotic, for testing only |

`.env` is gitignored. Add it **before** your first commit - a key in git
history has leaked.

---

## 9. Usage

```bash
# The common case
python -m app dub input.mkv -o output_vi.mp4

# Inspect before committing to a run
python -m app inspect input.mov
python -m app dub input.mov --dry-run          # cost + runtime estimate

# Hint the speaker count - this materially improves diarization
python -m app dub interview.mp4 --min-speakers 2 --max-speakers 2

# Fix a pronoun decision and re-run cheaply
python -m app speakers <job-id>                # inspect the table
#   ...edit work/<job-id>/09_speakers.json...
python -m app dub input.mkv --job-id <job-id>  # ASR/diarization are reused
```

### All commands

| Command | Purpose |
|---|---|
| `dub` | Full pipeline |
| `inspect` | Container, codecs, streams, dubbing support |
| `transcribe` | Transcribe and diarize only |
| `status <job>` | Per-stage checkpoint status |
| `speakers <job>` | Speaker table and pronoun assignments |
| `qc <job>` | Quality report |
| `voices` | Vietnamese voices available from the configured engine |
| `resume <job>` | Continue from the last completed stage |
| `doctor` | Environment check |

### Useful flags

```
--transcript FILE          use an existing SRT/VTT instead of running ASR
--tts vieneu|gemini|google|elevenlabs|espeak
--translator gemini|anthropic|openai|passthrough
--diarization pyannote|spectral
--separation auto|force|skip
--min-speakers / --max-speakers
--audio-stream N           override multi-stream selection
--force-stage S12          re-run a specific stage
--syllable-rate 5.4        calibrated Vietnamese speaking rate
--emit-subtitles           also write .vi.srt and .en.srt
--allow-reencode           permit re-encoding when the codec cannot be copied
--dry-run                  estimate only
```

---

## 10. CLI examples

```bash
# Preserve background music explicitly
python -m app dub trailer.mov --separation force -o trailer_vi.mp4

# Fully offline: existing subtitles, local diarization, robotic TTS
python -m app dub lecture.mp4 \
    --transcript lecture.srt \
    --diarization spectral \
    --tts espeak \
    --separation skip

# Premium render for a showcase
python -m app dub scene.mkv --tts elevenlabs --emit-subtitles

# Non-MP4 output
python -m app dub source.avi -o result.mkv
```

---

## 11. Configuration

`configs/default.yaml` holds every tunable; each maps to a CLI flag. Key values:

```yaml
tts:
  provider: vieneu             # local, free; gemini | google | elevenlabs | espeak

asr:
  model: large-v3              # large-v3-turbo is faster, slightly weaker
  compute_type: int8_float16   # ~2.9 GB - fits a 6 GB card

timing:
  max_pace: 1.10               # preferred lever: TTS-side rate control
  max_stretch: 1.10            # transparent post-hoc stretch
  hard_stretch: 1.15           # absolute cap; beyond this, flag instead
  vi_syllable_rate: 4.30       # measured for VieNeu - recalibrate per voice

mixing:
  target_lufs: -16.0           # web/streaming; -23 for EBU broadcast
  duck_release_ms: 400         # slow enough that music does not pump

runtime:
  work_dir: work               # keep OUTSIDE any cloud-synced folder
```

### Calibrate the syllable rate before trusting fit numbers

`vi_syllable_rate` is an estimate, and the whole timing system depends on it:

```bash
python scripts/calibrate_syllable_rate.py --tts vieneu
```

It fits `duration = syllables / rate + intercept` over sentences of known
length. The intercept is not optional - it captures per-utterance onset and
offset overhead, and ignoring it systematically under-budgets short lines.

Measured on the reference machine:

| Voice | Rate | Intercept |
|---|---|---|
| VieNeu-TTS (default preset) | **4.30 syl/s** | 0.262 s |
| espeak-ng (Linux) | 3.98 syl/s | 0.40 s (RMSE 0.13 s) |

Rates are per-voice - measure the voice you actually ship.

---

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FFMPEG_NOT_FOUND` | FFmpeg is not on PATH. See §5. |
| `NO_AUDIO_STREAM` | The file has no audio. Check you passed the right file. |
| `UNSUPPORTED_MEDIA` | ffprobe could not parse it - corrupt, or your FFmpeg build lacks the codec. |
| CUDA OOM | Lower `separation.segment`, use `--asr-model large-v3-turbo`, or `--device cpu`. |
| pyannote 401/403 | Model conditions not accepted with the account owning `HF_TOKEN`. See §7. |
| Wrong Vietnamese pronouns | Expected on ambiguous dialogue. Edit `09_speakers.json` and re-run with `--job-id`. |
| Speaker attribution wrong | pyannote scores 50% DER on cinematic audio. Pass `--min-speakers`/`--max-speakers`, or edit `11_voice_map.json`. |
| Dub sounds rushed | Calibrate the syllable rate (§11). An over-high rate over-budgets every line. |
| Music pumping | Raise `mixing.duck_release_ms` to 500–600. |
| Many `segment_overflow` flags | Translations are too long. Check the syllable rate, and consider a slower `--tts` voice. |

Set `DUB_DEBUG=1` for per-segment logging. Every run writes a machine-readable
`run.jsonl` in the job directory.

---

## 13. Development

```
app/
├── cli/          Typer commands
├── config/       YAML + env settings, secrets
├── core/         models · errors · logging · checkpointing
├── media/        ffmpeg adapter · probe · extract · mux
├── audio/        io · separation · mixing · timestretch
├── vad/          Silero · WebRTC · energy
├── asr/          faster-whisper · transcript import
├── alignment/    WhisperX forced alignment · proportional fallback
├── diarization/  pyannote · spectral clustering fallback
├── translation/  prompts · LLM clients · context pre-pass
├── tts/          VieNeu · Gemini · Google · ElevenLabs · espeak
├── voices/       speaker → voice assignment
├── timing/       syllable budget · fit cascade
├── qc/           quality report · subtitles
├── pipeline/     stage orchestration · merge · estimate
└── utils/        hashing · gpu · retry
```

Adding a TTS engine means implementing `TTSEngine.generate()` and
`list_voices()`, then registering it in `app/tts/engines.py::build_tts`. Nothing
else in the pipeline changes.

```bash
ruff check app tests
mypy app
```

---

## 14. Testing

```bash
python scripts/make_fixtures.py          # real encoded files, 11 containers
python scripts/make_speech_fixture.py    # two-speaker dialogue + music bed
python -m pytest -q
python -m pytest -q -m "not slow"        # skip end-to-end runs
```

**130 tests, all passing.** The suite runs fully offline - no API keys, no model
downloads, no network. It covers:

- every container in the format matrix, with real encoded fixtures
- invalid inputs (empty, corrupt, non-media, audio-less) failing with
  actionable errors
- multi-stream selection and override
- the syllable budget and all seven fit levers
- the anti-drift invariant, driven with deliberately over-long clips
- **video bitstream identity** - the output video stream hashes identically to
  the input, proving no re-encoding
- loudness landing within 1.5 LU of the −16 LUFS target, without clipping
- checkpoint reuse, forced re-runs, and per-segment TTS regeneration
- editing `speakers.json` invalidating translation but not ASR or diarization
- secret redaction in logs

---

## 15. Limitations

Stated plainly, because a project that names its own failure modes is more
useful than one that claims none.

- **Speaker attribution degrades on hard audio.** pyannote 3.1 publishes 50%
  DER on AVA-AVD (movie/TV audio). On cinematic content with music, overlap and
  noise, expect visible errors. Mitigations: diarize the separated vocals stem,
  pass speaker-count hints, edit `11_voice_map.json`.
- **Overlapping speech is detected but not resolved.** Segments are flagged
  `overlap_speech`; they are not separated into distinct speakers.
- **Sung vocals are removed by source separation** and are not replaced. A
  musical number loses its vocal. There is no good automatic fix.
- **Lip movements are not modified.** This is audio dubbing. Lip-sync models
  need 8–18 GB VRAM and require clean frontal faces; they are out of scope.
- **Vietnamese pronoun inference is best-effort.** It is a genuine judgement
  call that depends on context a model may not have. Review
  `09_speakers.json` for anything that matters.
- **Emotional nuance is only partly carried** from the original performance
  into TTS.
- **espeak-ng is not a production voice.** It is a robotic fallback that keeps
  the pipeline runnable without credentials. Measured Vietnamese rates differ by
  platform: **3.98 syl/s on Linux, 2.51 syl/s on Windows** against a real-TTS
  rate nearer 5-6. At half speed, natural Vietnamese lines cannot fit their
  slots, so a `--tts espeak` run will report a low fit rate and a QC **FAIL**.
  That is the QC gate working, not a pipeline defect - meaningful fit numbers
  require a real TTS. Raise `tts.espeak_base_wpm` if you want espeak to keep up.
- **The length-fit cascade needs a real translator.** With
  `--translator passthrough` the LLM rewrite lever (L5) is unavailable, so only
  borrow/pace/stretch can act and they cap at 1.15. Overlong lines cannot be
  rescued. Use a real provider for real timing results.
- **Voice cloning is deliberately not implemented.** Cross-lingual cloning
  carries English phonetics into Vietnamese, drifts between calls, and raises
  consent questions. Generic voices are more consistent and defensible.

---

## 16. Licence considerations

**The FFmpeg trap.** FFmpeg's licence depends on how it was built:
`--enable-gpl` (x264/x265) makes it **GPL**; `--enable-nonfree` makes it
**non-redistributable**. Most prebuilt Windows binaries are GPL builds.
Because this pipeline defaults to `-c:v copy` it **never encodes video**, so an
**LGPL** build is sufficient for the normal path. `python -m app doctor`
reports which build you have.

| Component | Licence | Commercial |
|---|---|---|
| faster-whisper, Whisper weights, CTranslate2 | MIT | yes |
| WhisperX | BSD-2 | yes |
| pyannote.audio + speaker-diarization-3.1 | MIT (gated) | yes |
| Silero VAD | MIT | yes |
| Demucs | MIT | yes (feature-frozen upstream) |
| Rubber Band (via FFmpeg) | GPL / commercial | **set `stretch_engine: atempo` to avoid** |
| NLLB-200 | **CC-BY-NC-4.0** | **no** - fallback only |
| viXTTS / XTTS-v2 / F5-TTS-Vietnamese | **non-commercial** | **no** - not used here |
| VieNeu-TTS | Apache 2.0 | yes - the clean local-TTS path |
| Google Cloud TTS, ElevenLabs | commercial ToS | yes |

**A fully clean commercial stack exists:** LGPL FFmpeg with `-c:v copy` and
`atempo`, faster-whisper (MIT), WhisperX (BSD-2), pyannote (MIT), Silero (MIT),
Demucs (MIT), a commercial LLM API, and Google or ElevenLabs TTS.

**Voice cloning** raises consent and likeness questions independent of any model
licence. The generic-voice design avoids them.

---

## Current status

- [x] Full pipeline implemented, 130/130 tests passing on the target machine
- [x] GPU ASR + alignment + VAD verified on RTX 4050
- [x] Local VieNeu-TTS and free-tier Gemini TTS added; VieNeu rate calibrated
- [x] End-to-end run with Gemini translation on a real clip (NASA Minute, 50 s): 11/11 lines fitted, zero drift
- [ ] Same run with the VieNeu voice (blocked locally by Windows Smart App Control; runs in Colab)
- [ ] pyannote diarization enabled (`HF_TOKEN`)
- [x] Demucs separation run on a real clip with music (background ratio 0.38, bed preserved)
- [ ] Benchmark table (runtime, fit rate, QC verdict) on 2-3 real clips

The last recorded end-to-end run (two-speaker fixture with music) used every
fallback at once: Whisper `small`, spectral diarization, passthrough
translation and espeak. QC correctly returned **FAIL** (3/8 segments fitted),
which is the expected result for that configuration, not a pipeline defect.

---

## What was verified where

The environment this was built in had no GPU, no API keys, and no access to
Hugging Face, so the record is explicit:

**Verified on the target machine** (Windows 11, RTX 4050 Laptop 6 GB, driver
581.86, Python 3.11.9, torch 2.5.1+cu121, FFmpeg 9.0.2) - **130/130 tests pass**;
faster-whisper transcribing on CUDA (27 s of audio in 3.0 s); WhisperX alignment;
Silero VAD; the full dub producing a playable MP4 with the video bitstream copied
unchanged.

Two environment traps worth recording:

- **CTranslate2 vs cuDNN.** faster-whisper needs CTranslate2 built against the
  same cuDNN major version torch ships. torch 2.5.1+cu121 bundles cuDNN **9**,
  but CTranslate2 **4.4** wants cuDNN 8 and fails with
  `Could not locate cudnn_ops_infer64_8.dll`. Install `ctranslate2>=4.5`.
  WhisperX pins `<4.5`; that pin is over-cautious and 4.8 works.
- **PyPI's Windows torch wheel is CPU-only** (~124 MB). The CUDA build
  (~2.4 GB) only exists on `download.pytorch.org`. If `torch.cuda.is_available()`
  is False, that is almost always why.

**Also verified in a Linux container** - media ingestion across 11 containers;
extraction; VAD; spectral diarization (2 speakers, 8/8 turns correct on the
fixture); transcript import; voice assignment; espeak Vietnamese synthesis; the
full fit cascade; absolute-anchor assembly; ducking and EBU R128 normalisation
(−16.0 LUFS, no clipping); `-c:v copy` muxing with bitstream-identical video;
checkpoint reuse and per-segment regeneration; the calibration script.

**Implemented but not executed here** - faster-whisper, WhisperX alignment,
pyannote diarization, Demucs separation, and the Gemini/Anthropic/OpenAI,
Google Chirp 3 HD and ElevenLabs clients. These are real integrations against
published APIs, not stubs, and each fails with an actionable message when its
dependency or credential is missing. Run `python -m app doctor` after
installing extras to confirm them on your machine.
