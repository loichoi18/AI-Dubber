"""LLM client abstraction — Gemini, Anthropic, OpenAI behind one interface.

Kept deliberately small: the pipeline needs exactly one operation, "send a
system+user prompt and get JSON back". Everything vendor-specific is confined
to the three adapters.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from app.config.settings import Secrets, TranslationConfig
from app.core.errors import EngineUnavailableError, TranslationError
from app.core.logging import get_logger
from app.utils.retry import with_retry

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)

# Model ids rot between releases, so `model: auto` probes for a current one
# instead of failing months later with an opaque 404. Flash-class models are
# listed first: they are what the free tier covers and they are more than
# capable enough for dialogue translation.
GEMINI_TEXT_CANDIDATES = (
    "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash",
    "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
)
ANTHROPIC_DEFAULT = "claude-sonnet-5"
OPENAI_DEFAULT = "gpt-5"


def extract_json(text: str) -> Any:
    """Parse JSON from a model response, tolerating code fences and preamble."""
    if not text or not text.strip():
        raise ValueError("empty response")
    cleaned = _FENCE.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fall back to the outermost JSON object or array in the text.
    for opener, closer in (("[", "]"), ("{", "}")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in response: {cleaned[:200]}")


class LLMClient(ABC):
    name = "base"

    @abstractmethod
    def complete(self, system: str, user: str, *,
                 temperature: float = 0.3, max_tokens: int = 8192) -> str:
        ...

    def complete_json(self, system: str, user: str, *, attempts: int = 3,
                      temperature: float = 0.3, metrics=None) -> Any:
        def once() -> Any:
            return extract_json(self.complete(system, user,
                                              temperature=temperature))
        return with_retry(once, attempts=attempts, stage="translation",
                          what=f"{self.name} request", metrics=metrics,
                          retry_on=(Exception,))


class GeminiClient(LLMClient):
    name = "gemini"

    def __init__(self, cfg: TranslationConfig, secrets: Secrets) -> None:
        self.cfg = cfg
        self.api_key = secrets.require("gemini", stage="translation",
                                       component="gemini")
        try:
            from google import genai
        except ImportError as e:
            raise EngineUnavailableError(
                "google-genai is not installed",
                stage="translation", component="gemini",
                action="pip install google-genai",
            ) from e
        self._client = genai.Client(api_key=self.api_key)
        self.model = self._resolve_model(cfg.model)

    def _resolve_model(self, requested: str) -> str:
        """Pick a text model this key can reach.

        `auto` probes the live list, best model first. `auto-lite` prefers
        Flash-Lite models, which carry larger free-tier daily quotas - the
        right choice for a public demo sharing one key.
        """
        log = get_logger()
        if requested and requested not in ("auto", "auto-lite"):
            return requested
        try:
            available = {m.name.replace("models/", "")
                         for m in self._client.models.list()}
        except Exception as e:
            raise TranslationError(
                f"could not list Gemini models: {e}",
                stage="translation", component="gemini",
                action="Check GEMINI_API_KEY is valid and you have network access.",
            ) from e
        order = list(GEMINI_TEXT_CANDIDATES)
        if requested == "auto-lite":
            order.sort(key=lambda m: "lite" not in m)   # stable: lite first
        for candidate in order:
            if candidate in available:
                log.info("translation", f"auto-selected model: {candidate}")
                return candidate
        flash = sorted(n for n in available
                       if "flash" in n.lower() and "tts" not in n.lower()
                       and "image" not in n.lower() and "live" not in n.lower())
        if flash:
            log.warn("translation", f"no known model matched; using {flash[0]}")
            return flash[0]
        raise TranslationError(
            "no usable text model is available to this API key",
            stage="translation", component="gemini",
            action=("Check the key at https://aistudio.google.com/apikey, or set "
                    "translation.model explicitly in configs/default.yaml."))

    def complete(self, system: str, user: str, *, temperature: float = 0.3,
                 max_tokens: int = 8192) -> str:
        from google.genai import types
        resp = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                max_output_tokens=max_tokens,
                response_mime_type="application/json",
            ),
        )
        return resp.text or ""


class AnthropicClient(LLMClient):
    name = "anthropic"

    def __init__(self, cfg: TranslationConfig, secrets: Secrets) -> None:
        self.cfg = cfg
        key = secrets.require("anthropic", stage="translation",
                              component="anthropic")
        try:
            import anthropic
        except ImportError as e:
            raise EngineUnavailableError(
                "anthropic is not installed",
                stage="translation", component="anthropic",
                action="pip install anthropic",
            ) from e
        self._client = anthropic.Anthropic(api_key=key)
        self.model = ANTHROPIC_DEFAULT if cfg.model in ("", "auto", "auto-lite") else cfg.model

    def complete(self, system: str, user: str, *, temperature: float = 0.3,
                 max_tokens: int = 8192) -> str:
        msg = self._client.messages.create(
            model=self.model, max_tokens=max_tokens,
            temperature=temperature, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, cfg: TranslationConfig, secrets: Secrets) -> None:
        self.cfg = cfg
        key = secrets.require("openai", stage="translation", component="openai")
        try:
            from openai import OpenAI
        except ImportError as e:
            raise EngineUnavailableError(
                "openai is not installed",
                stage="translation", component="openai",
                action="pip install openai",
            ) from e
        self._client = OpenAI(api_key=key)
        self.model = OPENAI_DEFAULT if cfg.model in ("", "auto", "auto-lite") else cfg.model

    def complete(self, system: str, user: str, *, temperature: float = 0.3,
                 max_tokens: int = 8192) -> str:
        resp = self._client.chat.completions.create(
            model=self.model, temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""


_CLIENTS = {"gemini": GeminiClient, "anthropic": AnthropicClient,
            "openai": OpenAIClient}


def build_llm(cfg: TranslationConfig, secrets: Secrets) -> LLMClient:
    cls = _CLIENTS.get(cfg.provider)
    if cls is None:
        raise TranslationError(
            f"unknown translation provider: {cfg.provider}",
            stage="translation",
            action=f"Valid providers: {', '.join(_CLIENTS)}, passthrough",
        )
    client = cls(cfg, secrets)
    get_logger().info("translation",
                      f"LLM provider: {cfg.provider} "
                      f"({getattr(client, 'model', cfg.model)})")
    return client
