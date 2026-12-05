"""Structured stage logging.

Produces the `[STAGE] message` format required by the spec, with timing, and a
machine-readable JSONL sidecar so runs can be analysed after the fact.

Secrets are redacted at the formatter level, so no caller can leak a key by
accident.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9\-_]{12,})"),
    re.compile(r"(hf_[A-Za-z0-9]{10,})"),
    re.compile(r"(AIza[A-Za-z0-9\-_]{10,})"),
    re.compile(r"(xi-api-key['\"]?\s*[:=]\s*['\"]?)([^\s'\"]+)"),
    re.compile(r"((?:api[_-]?key|token|secret|password)['\"]?\s*[:=]\s*['\"]?)([^\s'\",}]+)",
               re.IGNORECASE),
]

_HOME = re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+|/home/[^/\s]+|/Users/[^/\s]+")


def redact(text: str) -> str:
    """Remove secrets and usernames from a string before it is logged."""
    for pat in _SECRET_PATTERNS:
        if pat.groups == 1:
            text = pat.sub("***REDACTED***", text)
        else:
            text = pat.sub(r"\1***REDACTED***", text)
    return _HOME.sub("~", text)


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


@dataclass
class StageMetrics:
    """Observability counters for one stage."""
    stage: str
    started: float = field(default_factory=time.monotonic)
    duration_s: float = 0.0
    items: int = 0
    failures: int = 0
    retries: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "duration_s": round(self.duration_s, 3),
            "items": self.items,
            "failures": self.failures,
            "retries": self.retries,
            **self.extra,
        }


class PipelineLogger:
    """Wraps stdlib logging with stage tags and a JSONL event stream."""

    def __init__(self, name: str = "dubbing", jsonl_path: Path | None = None,
                 level: int = logging.INFO) -> None:
        self._log = logging.getLogger(name)
        self._log.setLevel(level)
        self._log.propagate = False
        if not self._log.handlers:
            h = logging.StreamHandler(sys.stdout)
            h.setFormatter(RedactingFormatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
            self._log.addHandler(h)
        self._jsonl = jsonl_path
        self.metrics: list[StageMetrics] = []

    # ── plain logging ──
    def info(self, stage: str, msg: str, **kw: Any) -> None:
        self._log.info(f"[{stage.upper():11}] {msg}")
        self._event("info", stage, msg, kw)

    def warn(self, stage: str, msg: str, **kw: Any) -> None:
        self._log.warning(f"[{stage.upper():11}] WARNING: {msg}")
        self._event("warning", stage, msg, kw)

    def error(self, stage: str, msg: str, **kw: Any) -> None:
        self._log.error(f"[{stage.upper():11}] ERROR: {msg}")
        self._event("error", stage, msg, kw)

    def debug(self, stage: str, msg: str, **kw: Any) -> None:
        self._log.debug(f"[{stage.upper():11}] {msg}")

    def _event(self, level: str, stage: str, msg: str, data: dict[str, Any]) -> None:
        if not self._jsonl:
            return
        try:
            self._jsonl.parent.mkdir(parents=True, exist_ok=True)
            rec = {"ts": time.time(), "level": level, "stage": stage,
                   "msg": redact(msg), **data}
            with self._jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass  # logging must never break the pipeline

    @contextmanager
    def stage(self, name: str, description: str = "") -> Iterator[StageMetrics]:
        """Times a stage and logs entry/exit. Always records, even on failure."""
        m = StageMetrics(stage=name)
        self.info(name, description or "starting...")
        try:
            yield m
        except Exception:
            m.duration_s = time.monotonic() - m.started
            m.failures += 1
            self.metrics.append(m)
            self.error(name, f"failed after {m.duration_s:.1f}s")
            raise
        m.duration_s = time.monotonic() - m.started
        self.metrics.append(m)
        tail = ""
        if m.items:
            tail += f" · {m.items} items"
        if m.failures:
            tail += f" · {m.failures} failed"
        if m.retries:
            tail += f" · {m.retries} retries"
        self.info(name, f"done in {m.duration_s:.1f}s{tail}")

    def summary(self) -> str:
        if not self.metrics:
            return "no stages recorded"
        total = sum(m.duration_s for m in self.metrics)
        rows = [f"  {m.stage:<14} {m.duration_s:>7.1f}s"
                + (f"  items={m.items}" if m.items else "")
                + (f"  failed={m.failures}" if m.failures else "")
                for m in self.metrics]
        return "\n".join(["", "Stage timings:", *rows, f"  {'TOTAL':<14} {total:>7.1f}s", ""])


_logger: PipelineLogger | None = None


def get_logger(jsonl_path: Path | None = None) -> PipelineLogger:
    global _logger
    if _logger is None:
        level = logging.DEBUG if os.getenv("DUB_DEBUG") else logging.INFO
        _logger = PipelineLogger(jsonl_path=jsonl_path, level=level)
    elif jsonl_path is not None:
        _logger._jsonl = jsonl_path
    return _logger
