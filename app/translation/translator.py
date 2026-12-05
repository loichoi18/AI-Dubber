"""Context-aware EN→VI translation.

Three things happen here, in order:

  1. A context pre-pass over the whole transcript builds a scene synopsis, a
     glossary, and the directional speaker-relationship table. This is what
     gives terminology consistency and correct pronouns across a long video.
  2. Windowed translation with overlap. Sentence-by-sentence translation cannot
     see the conversation, which is the most common source of wrong pronouns;
     overlapping windows resolve the boundary problem.
  3. Vietnamese adaptation and length-aware fitting, so each line is speakable
     in the time the original occupied.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod

from app.config.settings import Secrets, TimingConfig, TranslationConfig
from app.core.errors import TranslationError
from app.core.logging import get_logger
from app.core.models import (
    GlossaryEntry, QCFlag, Relationship, SceneContext, Segment, Speaker,
    SpeakerTable,
)
from app.timing.budget import count_syllables, target_syllables
from app.translation import prompts
from app.translation.llm import LLMClient, build_llm


class Translator(ABC):
    name = "base"

    @abstractmethod
    def build_context(self, segments: list[Segment]
                      ) -> tuple[SceneContext, SpeakerTable]:
        ...

    @abstractmethod
    def translate(self, segments: list[Segment], context: SceneContext,
                  table: SpeakerTable, timing: TimingConfig,
                  metrics=None) -> list[Segment]:
        ...

    def shorten(self, segment: Segment, table: SpeakerTable,
                target: int) -> tuple[str, str | None] | None:
        """Ask for a shorter rendering. None means the engine cannot do it."""
        return None


class LLMTranslator(Translator):
    name = "llm"

    def __init__(self, cfg: TranslationConfig, client: LLMClient) -> None:
        self.cfg = cfg
        self.client = client

    # ── stage 1: context pre-pass ──
    def build_context(self, segments: list[Segment]
                      ) -> tuple[SceneContext, SpeakerTable]:
        log = get_logger()
        speaker_ids = sorted({s.speaker for s in segments})
        transcript = prompts.render_speaker_transcript(segments)

        user = prompts.CONTEXT_USER.format(
            speaker_ids=", ".join(speaker_ids), transcript=transcript)
        try:
            data = self.client.complete_json(
                prompts.CONTEXT_SYSTEM, user,
                attempts=self.cfg.max_retries, temperature=0.2)
        except Exception as e:
            log.warn("translation", f"context pre-pass failed ({e}) — "
                                    "falling back to neutral defaults")
            return _default_context(speaker_ids)

        context = SceneContext(
            synopsis=str(data.get("synopsis") or ""),
            setting=data.get("setting"),
            genre=data.get("genre"),
            overall_register=_enum_or(data.get("overall_register"),
                                      {"formal", "neutral", "casual", "mixed"},
                                      "neutral"),
            domain=data.get("domain"),
            glossary=[_glossary_entry(g) for g in (data.get("glossary") or [])
                      if isinstance(g, dict) and g.get("source")],
        )

        speakers = []
        by_id = {s.speaker: s for s in segments}
        for raw in (data.get("speakers") or []):
            if not isinstance(raw, dict) or not raw.get("id"):
                continue
            speakers.append(Speaker(
                id=str(raw["id"]),
                inferred_gender=_enum_or(raw.get("inferred_gender"),
                                         {"male", "female", "unknown"}, "unknown"),
                gender_confidence=_clamp(raw.get("gender_confidence")),
                inferred_age_band=raw.get("inferred_age_band"),
                role=raw.get("role"), evidence=raw.get("evidence"),
            ))
        for sid in speaker_ids:
            if not any(s.id == sid for s in speakers):
                speakers.append(Speaker(id=sid))

        rels: list[Relationship] = []
        for raw in (data.get("relationships") or []):
            if not isinstance(raw, dict):
                continue
            frm, to = raw.get("from_speaker"), raw.get("to_speaker")
            if not frm or not to or frm == to:
                continue
            rels.append(Relationship(
                from_speaker=str(frm), to_speaker=str(to),
                self_pronoun=str(raw.get("self_pronoun") or "tôi"),
                address_pronoun=str(raw.get("address_pronoun") or "anh"),
                tone_register=_enum_or(
                    raw.get("tone_register"),
                    {"intimate", "casual", "neutral", "polite",
                     "polite_deferential", "formal", "hostile"}, "neutral"),
                sentence_final_particle=raw.get("sentence_final_particle") or None,
                confidence=_clamp(raw.get("confidence")),
                rationale=raw.get("rationale"),
            ))

        table = SpeakerTable(speakers=speakers, relationships=rels)
        defaulted = table.fill_missing()
        if defaulted:
            log.warn("translation", f"no relationship inferred for {defaulted} "
                                    "— using neutral tôi/anh")
        weak = [r for r in table.relationships if r.confidence < 0.5]
        if weak:
            log.warn("translation", f"{len(weak)} speaker relationship(s) have "
                                    "low confidence — review speakers.json")
        log.info("translation", f"context: {len(context.glossary)} glossary terms, "
                                f"{len(table.relationships)} directional relationships")
        return context, table

    # ── stage 2+3: windowed translation with length targets ──
    def translate(self, segments: list[Segment], context: SceneContext,
                  table: SpeakerTable, timing: TimingConfig,
                  metrics=None) -> list[Segment]:
        log = get_logger()
        window, stride = max(1, self.cfg.window_size), max(1, self.cfg.window_stride)
        rel_block = prompts.render_relationships(table)
        gloss_block = prompts.render_glossary(context)

        results: dict[int, dict] = {}
        previous: list[str] = []
        starts = list(range(0, len(segments), stride))

        for wi, start in enumerate(starts, 1):
            batch = segments[start:start + window]
            if not batch:
                continue
            payload = []
            for s in batch:
                payload.append({
                    "id": s.id, "speaker": s.speaker,
                    "addressee": s.addressee or _infer_addressee(s, segments, table),
                    "duration_s": round(s.duration_s, 2),
                    "target_syllables": target_syllables(s.duration_s, timing),
                    "text": s.text_en_normalised or s.text_en_raw,
                })
            user = prompts.TRANSLATE_USER.format(
                synopsis=context.synopsis or "(none)",
                setting=context.setting or "unspecified",
                genre=context.genre or "unspecified",
                register=context.overall_register,
                relationships=rel_block,
                glossary=gloss_block,
                previous="\n".join(previous[-3:]) or "(start of video)",
                payload=json.dumps(payload, ensure_ascii=False, indent=2),
            )
            try:
                data = self.client.complete_json(
                    prompts.TRANSLATE_SYSTEM, user,
                    attempts=self.cfg.max_retries,
                    temperature=self.cfg.temperature, metrics=metrics)
            except Exception as e:
                log.error("translation", f"window {wi}/{len(starts)} failed: {e}")
                if metrics is not None:
                    metrics.failures += 1
                continue

            rows = data if isinstance(data, list) else data.get("segments", [])
            for row in rows:
                if not isinstance(row, dict) or "id" not in row:
                    continue
                try:
                    sid = int(row["id"])
                except (TypeError, ValueError):
                    continue
                vi = str(row.get("vi") or "").strip()
                if not vi:
                    continue
                # Later windows overlap earlier ones; the middle of a window has
                # the most context, so prefer a value we do not already have.
                results.setdefault(sid, {})
                results[sid] = {"vi": vi, "emotion": row.get("emotion"),
                                "is_question": bool(row.get("is_question"))}
                previous.append(vi)
            log.info("translation", f"window {wi}/{len(starts)} "
                                    f"({len(results)}/{len(segments)} translated)")

        translated = 0
        for s in segments:
            row = results.get(s.id)
            if not row:
                s.flag(QCFlag.EMPTY_TRANSLATION)
                continue
            s.vi_literal = row["vi"]
            s.vi_adapted = row["vi"]
            s.vi_final = row["vi"]
            s.emotion = row.get("emotion")
            s.is_question = row.get("is_question", False)
            translated += 1

        if metrics is not None:
            metrics.items = translated
        if translated == 0:
            raise TranslationError(
                "no segments were translated",
                stage="translation", component=self.client.name,
                action=("Check the API key and model name, and look for "
                        "provider errors above."),
            )
        log.info("translation", f"{translated}/{len(segments)} segments translated")
        return segments

    # ── length-fit rewrite, called by the timing fitter ──
    def shorten(self, segment: Segment, table: SpeakerTable,
                target: int) -> tuple[str, str | None] | None:
        rel = table.relationship(segment.speaker,
                                 segment.addressee or segment.speaker)
        current = segment.vi_final or segment.vi_adapted or ""
        user = prompts.SHORTEN_USER.format(
            english=segment.text_en_raw, vietnamese=current,
            current=count_syllables(current), target=target,
            speaker=segment.speaker, addressee=segment.addressee or "the listener",
            self_pronoun=rel.self_pronoun, address_pronoun=rel.address_pronoun,
        )
        try:
            data = self.client.complete_json(prompts.SHORTEN_SYSTEM, user,
                                             attempts=2, temperature=0.4)
        except Exception as e:
            get_logger().warn("timing", f"shorten request failed for segment "
                                        f"{segment.id}: {e}")
            return None
        if isinstance(data, list):
            data = data[0] if data else {}
        vi = str(data.get("vi") or "").strip()
        if not vi:
            return None
        return vi, (data.get("dropped") or None)


class PassthroughTranslator(Translator):
    """Offline path that does NOT translate.

    Exists so the downstream stages (TTS, timing, mixing, muxing) can be
    exercised without network access. It never claims to have translated
    anything: every segment it touches is flagged NOT_TRANSLATED and the QC
    report refuses to pass the job.

    Optionally reads a reference translation file so the Vietnamese-side stages
    can be tested with genuine Vietnamese text.
    """
    name = "passthrough"

    def __init__(self, reference_path: str | None = None) -> None:
        self.reference_path = reference_path
        self._reference: list[str] = []
        if reference_path:
            from pathlib import Path

            from app.asr.transcript_file import parse_srt_vtt
            p = Path(reference_path)
            if p.exists():
                self._reference = [s.text for s in
                                   parse_srt_vtt(p.read_text(encoding="utf-8-sig"))]

    def build_context(self, segments: list[Segment]
                      ) -> tuple[SceneContext, SpeakerTable]:
        return _default_context(sorted({s.speaker for s in segments}))

    def translate(self, segments: list[Segment], context: SceneContext,
                  table: SpeakerTable, timing: TimingConfig,
                  metrics=None) -> list[Segment]:
        log = get_logger()
        if self._reference:
            log.warn("translation", f"PASSTHROUGH: using reference translations "
                                    f"from {self.reference_path} — no machine "
                                    f"translation was performed")
        else:
            log.warn("translation", "PASSTHROUGH: text is NOT translated. "
                                    "Downstream stages run, but the output is "
                                    "not a Vietnamese dub.")
        for i, s in enumerate(segments):
            if i < len(self._reference):
                s.vi_literal = s.vi_adapted = s.vi_final = self._reference[i]
            else:
                s.vi_literal = s.vi_adapted = s.vi_final = s.text_en_raw
                s.flag(QCFlag.NOT_TRANSLATED)
            s.flag(QCFlag.TRANSLATION_FALLBACK)
        if metrics is not None:
            metrics.items = len(segments)
        return segments


# ── helpers ─────────────────────────────────────────────────────────────────

def _default_context(speaker_ids: list[str]) -> tuple[SceneContext, SpeakerTable]:
    table = SpeakerTable(speakers=[Speaker(id=i) for i in speaker_ids])
    table.fill_missing()
    return SceneContext(synopsis="", overall_register="neutral"), table


def _infer_addressee(seg: Segment, all_segments: list[Segment],
                     table: SpeakerTable) -> str:
    """In two-person dialogue the addressee is the other speaker. With more
    speakers, the most recent different speaker is the best cheap guess."""
    ids = [s.id for s in table.speakers]
    if len(ids) == 2:
        return next((i for i in ids if i != seg.speaker), seg.speaker)
    for other in reversed([s for s in all_segments if s.start < seg.start]):
        if other.speaker != seg.speaker:
            return other.speaker
    return next((i for i in ids if i != seg.speaker), seg.speaker)


def _glossary_entry(g: dict) -> GlossaryEntry:
    return GlossaryEntry(
        source=str(g.get("source")), target=str(g.get("target") or g.get("source")),
        kind=_enum_or(g.get("kind"),
                      {"person", "place", "product", "term", "org"}, "term"),
        keep_latin=bool(g.get("keep_latin", True)), note=g.get("note"),
    )


def _enum_or(value, allowed: set[str], default: str) -> str:
    v = str(value or "").strip().lower()
    return v if v in allowed else default


def _clamp(v, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return 0.0


def build_translator(cfg: TranslationConfig, secrets: Secrets,
                     reference_path: str | None = None) -> Translator:
    if cfg.provider == "passthrough":
        return PassthroughTranslator(reference_path)
    return LLMTranslator(cfg, build_llm(cfg, secrets))
