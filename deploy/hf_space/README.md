---
title: AI Dubbing EN to VI
emoji: 🎬
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.30.0
python_version: "3.12"
app_file: space_app.py
startup_duration_timeout: 1h
pinned: false
license: mit
short_description: English video to Vietnamese dub - ASR, translation, TTS
tags:
  - speech
  - dubbing
  - vietnamese
  - whisper
  - text-to-speech
---

# AI Video Dubbing: English → Tiếng Việt

Upload a short English clip and get it back dubbed in Vietnamese, with
speaker-aware voices, timing fitted to the original, and the video stream
copied untouched.

**Pipeline:** VAD → faster-whisper → speaker diarization → context-aware LLM
translation with a directional Vietnamese pronoun table → VieNeu-TTS →
7-lever duration fit → EBU R128 mix → `-c:v copy` mux.

This Space runs on the free CPU tier, so the live tab uses a lighter config
(Whisper `small`, spectral diarization, no forced alignment) and caps clips at
45 seconds. The **Sample results** tab shows clips rendered with the full stack
(large-v3, WhisperX, Demucs) on an RTX 4050 laptop.

Source code: https://github.com/loichoi18/AI-Dubber
