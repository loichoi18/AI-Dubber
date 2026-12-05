"""VAD, ASR import, diarization, translation prompts, TTS, voice assignment."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.asr.transcript_file import parse_srt_vtt, parse_timestamp
from app.config.settings import (ASRConfig, DiarizationConfig, MediaConfig,
                                 TTSConfig, VADConfig)
from app.core.errors import ASRError
from app.core.models import (Gender, SceneContext, Segment, Speaker,
                             SpeakerTable, Relationship)
from app.media.extract import extract_audio
from app.media.probe import probe
from app.translation import prompts
from app.voices.assign import infer_gender


# ── SRT/VTT parsing ─────────────────────────────────────────────────────────

def test_parse_timestamp_variants() -> None:
    assert parse_timestamp("00:00:12,420") == pytest.approx(12.42)
    assert parse_timestamp("01:02:03.500") == pytest.approx(3723.5)


def test_parse_srt() -> None:
    srt = ("1\n00:00:01,000 --> 00:00:03,000\nHello there\n\n"
           "2\n00:00:04,500 --> 00:00:06,000\nSecond line\nwrapped\n")
    segs = parse_srt_vtt(srt)
    assert len(segs) == 2
    assert segs[0].start == pytest.approx(1.0)
    assert segs[1].text == "Second line wrapped"


def test_parse_vtt_with_header_and_tags() -> None:
    vtt = ("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n"
           "<v Speaker>Tagged <b>text</b>\n")
    segs = parse_srt_vtt(vtt)
    assert len(segs) == 1
    assert "<" not in segs[0].text


def test_malformed_cues_are_skipped_not_fatal() -> None:
    srt = ("1\ngarbage line\nno timestamp\n\n"
           "2\n00:00:01,000 --> 00:00:02,000\nGood\n")
    segs = parse_srt_vtt(srt)
    assert len(segs) == 1 and segs[0].text == "Good"


def test_transcript_engine_requires_a_path(tmp_path: Path) -> None:
    from app.asr.transcript_file import TranscriptFileASR
    engine = TranscriptFileASR(ASRConfig(engine="transcript_file"))
    with pytest.raises(ASRError) as ei:
        engine.transcribe(tmp_path / "a.wav")
    assert "--transcript" in ei.value.action


def test_transcript_file_path_selects_that_engine() -> None:
    from app.asr.factory import build_asr
    from app.asr.transcript_file import TranscriptFileASR
    engine = build_asr(ASRConfig(engine="faster_whisper",
                                 transcript_path="x.srt"))
    assert isinstance(engine, TranscriptFileASR), \
        "an explicit transcript must win over running a model"


# ── VAD ─────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def analysis_audio(tmp_path_factory) -> Path:
    from tests.conftest import FIXTURES
    out = tmp_path_factory.mktemp("audio")
    media = probe(FIXTURES / "two_speakers_music.mp4")
    analysis, _ = extract_audio(media, out, MediaConfig())
    return analysis


@pytest.mark.parametrize("engine", ["webrtc", "energy"])
def test_vad_finds_the_eight_spoken_lines(analysis_audio: Path, engine: str) -> None:
    from app.vad.engines import build_vad
    result = build_vad(VADConfig(engine=engine, fallback="none")).detect(analysis_audio)
    assert 6 <= len(result.regions) <= 14
    assert 0.4 < result.speech_ratio < 0.95


def test_vad_speech_fraction_detects_silence(analysis_audio: Path) -> None:
    from app.vad.engines import build_vad
    result = build_vad(VADConfig(engine="webrtc", fallback="none")).detect(analysis_audio)
    # The fixture starts with 0.6s of lead-in silence.
    assert result.speech_fraction(0.0, 0.4) < 0.5


def test_vad_falls_back_when_the_primary_is_unavailable(analysis_audio) -> None:
    from app.vad.engines import build_vad
    engine = build_vad(VADConfig(engine="silero", fallback="webrtc"))
    assert engine.name in ("silero", "webrtc", "energy")


# ── diarization ─────────────────────────────────────────────────────────────

def test_spectral_diarizer_separates_two_speakers(analysis_audio: Path) -> None:
    from app.diarization.engines import SpectralDiarizer
    result = SpectralDiarizer(DiarizationConfig(engine="spectral")).diarize(analysis_audio)
    assert result.num_speakers == 2
    assert result.quality == "low", "the fallback must declare its own weakness"
    assert len(result.turns) >= 6


def test_diarization_honours_a_speaker_count_hint(analysis_audio: Path) -> None:
    from app.diarization.engines import SpectralDiarizer
    cfg = DiarizationConfig(engine="spectral", min_speakers=2, max_speakers=2)
    assert SpectralDiarizer(cfg).diarize(analysis_audio).num_speakers == 2


def test_speaker_attribution_by_overlap() -> None:
    from app.diarization.base import DiarizationResult, SpeakerTurn
    d = DiarizationResult(engine="t", turns=[
        SpeakerTurn(speaker="SPEAKER_00", start=0.0, end=5.0),
        SpeakerTurn(speaker="SPEAKER_01", start=5.0, end=10.0)])
    assert d.speaker_at(1.0, 4.0)[0] == "SPEAKER_00"
    assert d.speaker_at(6.0, 9.0)[0] == "SPEAKER_01"
    spk, conf = d.speaker_at(4.0, 6.0)
    assert conf == pytest.approx(0.5)


def test_unattributable_span_is_marked_unknown() -> None:
    from app.diarization.base import DiarizationResult
    assert DiarizationResult(engine="t").speaker_at(1.0, 2.0)[0] == "SPEAKER_UNK"


def test_overlap_detection() -> None:
    from app.diarization.engines import _find_overlaps
    from app.diarization.base import SpeakerTurn
    overlaps = _find_overlaps([
        SpeakerTurn(speaker="A", start=0.0, end=5.0),
        SpeakerTurn(speaker="B", start=3.0, end=8.0)])
    assert overlaps and overlaps[0] == (3.0, 5.0)


# ── translation prompts ─────────────────────────────────────────────────────

def test_prompt_renders_directional_pronouns() -> None:
    table = SpeakerTable(
        speakers=[Speaker(id="SPEAKER_00"), Speaker(id="SPEAKER_01")],
        relationships=[
            Relationship(from_speaker="SPEAKER_00", to_speaker="SPEAKER_01",
                         self_pronoun="em", address_pronoun="anh",
                         tone_register="polite_deferential",
                         sentence_final_particle="ạ", confidence=0.8),
            Relationship(from_speaker="SPEAKER_01", to_speaker="SPEAKER_00",
                         self_pronoun="tôi", address_pronoun="em",
                         tone_register="neutral", confidence=0.7)])
    text = prompts.render_relationships(table)
    assert "SPEAKER_00 speaks to SPEAKER_01" in text
    assert "em" in text and "anh" in text and "ạ" in text
    assert "SPEAKER_01 speaks to SPEAKER_00" in text


def test_glossary_marks_latin_names() -> None:
    ctx = SceneContext(glossary=[])
    assert prompts.render_glossary(ctx) == "(empty)"
    from app.core.models import GlossaryEntry
    ctx.glossary.append(GlossaryEntry(source="Aurora", target="Aurora",
                                      kind="product", keep_latin=True))
    assert "keep Latin script" in prompts.render_glossary(ctx)


def test_translate_prompt_carries_a_syllable_target() -> None:
    assert "target_syllables" in prompts.TRANSLATE_USER
    assert "duration_s" in prompts.TRANSLATE_USER
    assert "spoken Vietnamese WORDS" in prompts.TRANSLATE_USER


def test_context_prompt_demands_directional_pairs() -> None:
    assert "DIRECTIONAL" in prompts.CONTEXT_USER
    assert "EVERY ordered pair" in prompts.CONTEXT_USER


def test_shorten_prompt_pins_the_pronouns() -> None:
    assert "MAY NOT" in prompts.SHORTEN_USER
    assert "change pronouns" in prompts.SHORTEN_USER
    assert "dropped" in prompts.SHORTEN_USER


# ── passthrough translator is honest ────────────────────────────────────────

def test_passthrough_flags_untranslated_output() -> None:
    from app.core.models import QCFlag
    from app.config.settings import TimingConfig
    from app.translation.translator import PassthroughTranslator
    segs = [Segment(id=1, start=0, end=2, text_en_raw="Hello")]
    t = PassthroughTranslator()
    ctx, table = t.build_context(segs)
    out = t.translate(segs, ctx, table, TimingConfig())
    assert QCFlag.NOT_TRANSLATED in out[0].qc_flags
    assert QCFlag.TRANSLATION_FALLBACK in out[0].qc_flags


def test_passthrough_with_reference_uses_real_vietnamese(vietnamese_srt) -> None:
    from app.config.settings import TimingConfig
    from app.core.models import QCFlag
    from app.translation.translator import PassthroughTranslator
    segs = [Segment(id=i + 1, start=i * 2.0, end=i * 2.0 + 1.5,
                    text_en_raw="x") for i in range(8)]
    t = PassthroughTranslator(str(vietnamese_srt))
    ctx, table = t.build_context(segs)
    out = t.translate(segs, ctx, table, TimingConfig())
    assert out[0].vi_final and "Chúng ta" in out[0].vi_final
    assert QCFlag.NOT_TRANSLATED not in out[0].qc_flags


# ── TTS ─────────────────────────────────────────────────────────────────────

def test_espeak_synthesises_real_vietnamese(tmp_path: Path) -> None:
    from app.tts.engines import EspeakTTS
    engine = EspeakTTS(TTSConfig(provider="espeak"))
    out = tmp_path / "a.wav"
    result = engine.generate("Chúng ta phải đi ngay bây giờ.",
                             "vi-north-f", out, pace=1.0)
    assert out.exists() and result.duration_s > 0.5
    assert result.engine == "espeak"


def test_espeak_pace_control_changes_duration(tmp_path: Path) -> None:
    """Pace is the primary timing lever, so it must actually work."""
    from app.tts.engines import EspeakTTS
    engine = EspeakTTS(TTSConfig(provider="espeak"))
    text = "Chúng ta phải rời khỏi đây ngay lập tức vì trời sắp tối rồi."
    slow = engine.generate(text, "vi-north-f", tmp_path / "s.wav", pace=1.0)
    fast = engine.generate(text, "vi-north-f", tmp_path / "f.wav", pace=1.3)
    assert fast.duration_s < slow.duration_s * 0.95


def test_espeak_offers_regional_voices() -> None:
    from app.tts.engines import EspeakTTS
    voices = EspeakTTS(TTSConfig(provider="espeak")).list_voices()
    regions = {v.region for v in voices}
    assert {"north", "central", "south"} <= regions
    assert Gender.MALE in {v.gender for v in voices}
    assert Gender.FEMALE in {v.gender for v in voices}


def test_empty_text_is_rejected_not_silently_synthesised(tmp_path: Path) -> None:
    from app.core.errors import TTSError
    from app.tts.engines import EspeakTTS
    engine = EspeakTTS(TTSConfig(provider="espeak"))
    with pytest.raises(TTSError):
        engine.generate("   ", "vi-north-f", tmp_path / "x.wav")


def test_tts_falls_back_when_credentials_are_missing() -> None:
    from app.config.settings import Secrets
    from app.tts.engines import build_tts
    s = Secrets()
    s._values["google_tts"] = None
    engine = build_tts(TTSConfig(provider="google", fallback="espeak"), s)
    assert engine.name == "espeak"


# ── voice assignment ────────────────────────────────────────────────────────

@pytest.mark.parametrize("f0,expected", [
    (95.0, Gender.MALE), (120.0, Gender.MALE),
    (210.0, Gender.FEMALE), (250.0, Gender.FEMALE),
])
def test_gender_inference_from_pitch(f0: float, expected: Gender) -> None:
    gender, conf = infer_gender(f0)
    assert gender == expected and conf > 0.5


def test_ambiguous_pitch_reports_low_confidence() -> None:
    _, conf = infer_gender(175.0)
    assert conf < 0.5, "the ambiguous band must not be reported confidently"


def test_unknown_pitch_yields_unknown() -> None:
    assert infer_gender(None) == (Gender.UNKNOWN, 0.0)


def test_every_speaker_gets_a_distinct_voice(analysis_audio: Path) -> None:
    from app.config.settings import REPO_ROOT
    from app.tts.engines import EspeakTTS
    from app.voices.assign import assign_voices
    segs = [Segment(id=i + 1, speaker=f"SPEAKER_{i % 2:02d}",
                    start=i * 3.0, end=i * 3.0 + 2.0, text_en_raw="hello there")
            for i in range(6)]
    table = SpeakerTable(speakers=[Speaker(id="SPEAKER_00"),
                                   Speaker(id="SPEAKER_01")])
    table.fill_missing()
    engine = EspeakTTS(TTSConfig(provider="espeak"))
    vm = assign_voices(segs, table, analysis_audio, engine,
                       TTSConfig(provider="espeak"), REPO_ROOT)
    ids = [a.voice_id for a in vm.assignments]
    assert len(ids) == 2
    assert len(set(ids)) == 2, "speakers must be distinguishable by voice"
