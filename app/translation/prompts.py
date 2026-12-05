"""Translation prompt templates.

The hard problem in EN→VI dubbing is not lexical translation, it is that
Vietnamese has no neutral pronouns. Every line encodes the relationship between
a specific pair of speakers — age, gender, status, intimacy — and choosing
wrong produces a dub that is socially wrong rather than merely inelegant.

That information lives in the scene, not the sentence, so it is inferred once
in a pre-pass and then supplied to every translation request.
"""
from __future__ import annotations

from app.core.models import SceneContext, SpeakerTable

# ── pre-pass: scene, glossary, speaker relationships ────────────────────────

CONTEXT_SYSTEM = """\
You analyse English dialogue transcripts to prepare them for Vietnamese dubbing.
You output strict JSON only. No prose, no markdown fences, no commentary."""

CONTEXT_USER = """\
Below is a speaker-labelled transcript of a video.

Produce JSON with exactly this shape:
{{
  "synopsis": "<2-3 sentences: what happens and who is involved>",
  "setting": "<where and when, or null>",
  "genre": "<e.g. workplace drama, tutorial, interview, documentary>",
  "overall_register": "formal | neutral | casual | mixed",
  "domain": "<subject domain, or null>",
  "glossary": [
    {{"source": "<term>", "target": "<Vietnamese rendering>",
      "kind": "person|place|product|term|org", "keep_latin": true,
      "note": "<why, or null>"}}
  ],
  "speakers": [
    {{"id": "SPEAKER_00", "inferred_gender": "male|female|unknown",
      "gender_confidence": 0.0, "inferred_age_band": "<e.g. 20-35>",
      "role": "<their role in this scene>",
      "evidence": "<the specific lines supporting this>"}}
  ],
  "relationships": [
    {{"from_speaker": "SPEAKER_00", "to_speaker": "SPEAKER_01",
      "self_pronoun": "<Vietnamese first-person pronoun>",
      "address_pronoun": "<Vietnamese second-person pronoun>",
      "tone_register": "intimate|casual|neutral|polite|polite_deferential|formal|hostile",
      "sentence_final_particle": "<ạ, nhé, or null>",
      "confidence": 0.0,
      "rationale": "<why this pronoun pair>"}}
  ]
}}

CRITICAL RULES FOR relationships:
- Relationships are DIRECTIONAL. Emit one object for EVERY ordered pair of
  speakers. A junior saying "em/anh" to a senior pairs with that senior saying
  "tôi/em" back. A symmetric table is wrong.
- Base the pronoun choice on evidence in the transcript: forms of address,
  titles, deference markers, topic, apparent age and status. Put that evidence
  in "rationale".
- Foreign personal names stay in Latin script; set keep_latin true.
- If the evidence is weak, choose the safe neutral pair (tôi / anh or chị) and
  set confidence below 0.5 so a human knows to check it.

Speakers present: {speaker_ids}

TRANSCRIPT:
{transcript}"""


# ── pass 1: windowed, context-carrying translation ──────────────────────────

TRANSLATE_SYSTEM = """\
You are a professional Vietnamese dubbing translator. You produce natural
spoken Vietnamese dialogue, not literal translation. Output strict JSON only."""

TRANSLATE_USER = """\
=== SCENE CONTEXT ===
{synopsis}
Setting: {setting} | Genre: {genre} | Register: {register}

=== SPEAKER RELATIONSHIPS (directional — obey exactly) ===
{relationships}

=== GLOSSARY (use these exact renderings every time) ===
{glossary}

=== PREVIOUSLY TRANSLATED (continuity only — do not re-translate) ===
{previous}

=== TRANSLATE THESE ===
{payload}

RULES:
1. Natural SPOKEN Vietnamese. Use spoken connectives (nhưng mà, nên, thế là),
   not written ones (tuy nhiên, do đó).
2. Use the pronoun pair from the relationship table for that speaker pair.
   Never invent a different one.
3. Add sentence-final particles where natural (ạ, nhé, đấy, thôi, mà).
   Vietnamese dialogue without particles sounds like a machine.
4. Write numbers, dates and abbreviations as spoken Vietnamese WORDS, never
   digits. The TTS engine has no custom-pronunciation support for Vietnamese.
5. Keep foreign names in Latin script exactly as the glossary gives them.
6. Adapt idioms to Vietnamese equivalents. Convert imperial units to metric.
7. Aim for target_syllables (within about 20%). One Vietnamese syllable is one
   space-separated word. The line must be speakable within duration_s seconds.
8. Preserve the emotional tone and the speaker's level of certainty.

OUTPUT a JSON array, one object per input id:
[{{"id": <id>, "vi": "<translation>", "syllables": <count>,
   "emotion": "neutral|happy|sad|angry|urgent|surprised",
   "is_question": true|false}}]"""


# ── pass 2: length-fitting rewrite ──────────────────────────────────────────

SHORTEN_SYSTEM = """\
You compress Vietnamese dialogue to fit a time constraint. Output JSON only."""

SHORTEN_USER = """\
This line is too long to speak in the time available.

Original English  : {english}
Current Vietnamese: {vietnamese}  ({current} syllables)
Required          : {target} syllables maximum
Speaker           : {speaker} addressing {addressee}
Required pronouns : {self_pronoun} / {address_pronoun}

Rewrite it shorter while preserving:
  - the core meaning and any critical information
  - the exact pronoun pair above
  - the register and emotional tone

You MAY: drop redundant words, use a shorter synonym, drop an optional
sentence-final particle, leave an implied subject implicit (Vietnamese allows
subject dropping more freely than English).

You MAY NOT: change the meaning, change pronouns, or make the line rude.

OUTPUT: {{"vi": "<shorter version>", "syllables": <count>,
          "dropped": "<what nuance was lost, or null>"}}"""


# ── renderers ───────────────────────────────────────────────────────────────

def render_relationships(table: SpeakerTable) -> str:
    if not table.relationships:
        return "(none inferred — use neutral tôi / anh for everyone)"
    lines: list[str] = []
    for r in table.relationships:
        particle = r.sentence_final_particle or "none"
        lines.append(
            f"When {r.from_speaker} speaks to {r.to_speaker}:\n"
            f'    "I"   -> {r.self_pronoun}\n'
            f'    "you" -> {r.address_pronoun}\n'
            f"    register: {r.tone_register}\n"
            f"    sentence-final particle: {particle}"
        )
    return "\n".join(lines)


def render_glossary(context: SceneContext) -> str:
    if not context.glossary:
        return "(empty)"
    return "\n".join(
        f"  {g.source} -> {g.target}"
        f"{'  [keep Latin script]' if g.keep_latin else ''}"
        f"{'  (' + g.note + ')' if g.note else ''}"
        for g in context.glossary
    )


def render_speaker_transcript(segments, limit: int | None = None) -> str:
    rows = segments if limit is None else segments[:limit]
    return "\n".join(
        f"[{s.start:7.2f}] {s.speaker}: {s.text_en_raw}" for s in rows
    )
