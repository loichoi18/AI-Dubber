"""Retry with exponential backoff, wired to the pipeline logger so retry counts
appear in the observability output rather than silently."""
from __future__ import annotations

import random
import time
from typing import Callable, Iterable, TypeVar

from app.core.logging import get_logger

T = TypeVar("T")


def with_retry(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    retry_on: Iterable[type[BaseException]] = (Exception,),
    stage: str = "retry",
    what: str = "operation",
    metrics=None,
) -> T:
    retry_on = tuple(retry_on)
    log = get_logger()
    last: BaseException | None = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except retry_on as e:
            last = e
            if metrics is not None:
                metrics.retries += 1
            if i == attempts:
                break
            delay = min(max_delay, base_delay * (2 ** (i - 1)))
            delay *= 0.75 + random.random() * 0.5   # jitter
            log.warn(stage, f"{what} failed (attempt {i}/{attempts}): "
                            f"{type(e).__name__}: {e} — retrying in {delay:.1f}s")
            time.sleep(delay)
    assert last is not None
    raise last
