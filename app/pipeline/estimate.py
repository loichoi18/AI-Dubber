"""Cost and runtime estimation for --dry-run.

All figures are estimates derived from published rates, not measurements of the
current machine. They exist to catch order-of-magnitude surprises before a
long job starts, and they say so.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.config.settings import AppConfig
from app.core.models import MediaInfo
from app.utils.gpu import cuda_available

# Verified unit prices (see Phase 1 §L).
PRICE_PER_MCHAR = {
    "google": 30.0,        # Chirp 3 HD, first 1M chars/month free
    "elevenlabs": 100.0,   # $0.10 per 1K chars
    "espeak": 0.0,
}
GOOGLE_FREE_CHARS_PER_MONTH = 1_000_000

SPEECH_DENSITY = 0.60      # fraction of runtime that is speech
VI_CHARS_PER_SPEECH_SEC = 25.0

# Rough realtime factors per stage (GPU / CPU).
RTF = {
    "demucs": (0.30, 1.50), "asr": (0.13, 1.20), "alignment": (0.07, 0.30),
    "diarization": (0.10, 0.50), "tts": (0.20, 0.20), "mix": (0.06, 0.06),
}


@dataclass
class Estimate:
    duration_s: float
    speech_s: float
    vi_characters: int
    tts_cost_usd: float
    tts_cost_after_free_tier_usd: float
    llm_cost_usd: float
    total_cost_usd: float
    runtime_s: float
    device: str
    provider: str

    def render(self) -> str:
        m = self.runtime_s / 60
        return "\n".join([
            f"video duration      {self.duration_s/60:.1f} min",
            f"estimated speech    {self.speech_s/60:.1f} min "
            f"({SPEECH_DENSITY:.0%} density assumption)",
            f"Vietnamese chars    ~{self.vi_characters:,}",
            f"TTS provider        {self.provider} on {self.device}",
            f"TTS cost            ${self.tts_cost_usd:.2f} "
            f"(${self.tts_cost_after_free_tier_usd:.2f} within free tier)",
            f"translation cost    ~${self.llm_cost_usd:.2f}",
            f"TOTAL               ~${self.total_cost_usd:.2f}",
            f"estimated runtime   ~{m:.0f} min "
            f"({self.runtime_s/max(self.duration_s,1):.2f}x realtime)",
            "",
            "These are ESTIMATES from published rates, not measurements of",
            "this machine. Benchmark before relying on them.",
        ])


def estimate(media: MediaInfo, cfg: AppConfig) -> Estimate:
    dur = media.duration_s
    speech = dur * SPEECH_DENSITY
    chars = int(speech * VI_CHARS_PER_SPEECH_SEC)

    provider = cfg.tts.provider
    rate = PRICE_PER_MCHAR.get(provider, 0.0)
    tts_cost = chars / 1_000_000 * rate
    free = GOOGLE_FREE_CHARS_PER_MONTH if provider == "google" else 0
    billable = max(0, chars - free)
    tts_after_free = billable / 1_000_000 * rate

    # ~600 segments/hour, windowed translation plus rewrites and the pre-pass.
    llm_cost = 0.0
    if cfg.translation.provider != "passthrough":
        segments = max(1, int(speech / 3.5))
        windows = max(1, segments // max(1, cfg.translation.window_stride))
        in_tokens = windows * 1200 + 10_000
        out_tokens = windows * 200 + 2_000
        llm_cost = in_tokens / 1e6 * 0.30 + out_tokens / 1e6 * 2.50

    gpu = cuda_available()
    device = "cuda" if gpu else "cpu"
    idx = 0 if gpu else 1
    runtime = 0.0
    if cfg.separation.mode != "skip":
        runtime += dur * RTF["demucs"][idx]
    runtime += dur * RTF["asr"][idx]
    if cfg.alignment.enabled:
        runtime += dur * RTF["alignment"][idx]
    if cfg.diarization.enabled:
        runtime += dur * RTF["diarization"][idx]
    runtime += speech * RTF["tts"][idx]
    runtime += dur * RTF["mix"][idx]

    return Estimate(
        duration_s=dur, speech_s=speech, vi_characters=chars,
        tts_cost_usd=round(tts_cost, 4),
        tts_cost_after_free_tier_usd=round(tts_after_free, 4),
        llm_cost_usd=round(llm_cost, 4),
        total_cost_usd=round(tts_after_free + llm_cost, 4),
        runtime_s=runtime, device=device, provider=provider,
    )
