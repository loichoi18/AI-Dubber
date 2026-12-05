"""Syllable budgeting for Vietnamese.

Vietnamese is monosyllabic and orthographic words map almost 1:1 onto spoken
syllables, so counting is cheap and reliable — `len(text.split())` is a good
approximation. That is a real advantage over doing the same job for English.

The rate constant below is an ESTIMATE, not a measurement, and the whole timing
system depends on it. Calibrate it with scripts/calibrate_syllable_rate.py
before trusting the fit numbers.
"""
from __future__ import annotations

import re
import unicodedata

from app.config.settings import TimingConfig

_PUNCT = re.compile(r"[^\w\sÀ-ỹ]", re.UNICODE)
_DIGITS = re.compile(r"\d")


def count_syllables(text: str) -> int:
    """Count spoken Vietnamese syllables.

    Latin-script foreign words (kept deliberately untransliterated) are counted
    by their own rough syllable count rather than as one, because a TTS engine
    will take longer over "Aurora" than over "đi".
    """
    if not text or not text.strip():
        return 0
    cleaned = _PUNCT.sub(" ", text)
    total = 0
    for token in cleaned.split():
        if not token:
            continue
        if _DIGITS.search(token):
            # Digits should have been expanded upstream; if any survive, they
            # are spoken as several syllables each.
            total += max(1, len(_DIGITS.findall(token)) * 2)
            continue
        if _is_vietnamese(token):
            total += 1
        else:
            total += max(1, _latin_syllables(token))
    return total


def _is_vietnamese(token: str) -> bool:
    """Vietnamese tokens carry diacritics or use the Vietnamese letter set."""
    for ch in token:
        if unicodedata.combining(ch):
            return True
        name = unicodedata.name(ch, "")
        if "LATIN" in name and ("WITH" in name or "HORN" in name or "DONG" in name):
            return True
    return token.lower() in _VI_PLAIN


# Common Vietnamese syllables that carry no diacritic.
_VI_PLAIN = {
    "anh", "em", "toi", "ta", "ban", "cho", "con", "co", "cau", "chi", "ong",
    "ba", "di", "den", "la", "va", "cac", "khi", "cho", "ngay", "gio", "hai",
    "ba", "tam", "chin", "sao", "thi", "trong", "ngoai", "sang", "tam", "khong",
    "duoc", "roi", "nay", "do", "kia", "day", "tren", "duoi", "ra", "vao", "len",
}


def _latin_syllables(word: str) -> int:
    """Vowel-group heuristic for non-Vietnamese Latin words."""
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1:
        n -= 1
    return max(1, n)


def target_syllables(duration_s: float, cfg: TimingConfig) -> int:
    """How many syllables fit naturally in this many seconds?

    A pause allowance is subtracted so lines are not wall-to-wall speech, and
    the intercept accounts for per-utterance onset/offset overhead — ignoring
    it is why naive rate models underestimate short lines.
    """
    speakable = max(0.0, duration_s * (1.0 - cfg.pause_allowance)
                    - cfg.vi_syllable_intercept)
    return max(1, round(speakable * cfg.vi_syllable_rate))


def predicted_duration(syllables: int, cfg: TimingConfig) -> float:
    """Inverse of target_syllables — how long will this many syllables take?"""
    if cfg.vi_syllable_rate <= 0:
        return 0.0
    return syllables / cfg.vi_syllable_rate + cfg.vi_syllable_intercept
