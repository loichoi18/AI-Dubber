"""AI video dubbing pipeline.

Forces UTF-8 on stdout/stderr at import. On Windows the console defaults to a
legacy codepage (cp1252), which cannot encode Vietnamese — printing a
translated line would raise UnicodeEncodeError and kill the run. Since every
entry point imports this package, doing it here covers the CLI and scripts.
"""
from __future__ import annotations

import sys


def _force_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass        # already UTF-8, redirected, or not reconfigurable


_force_utf8()

__version__ = "0.1.0"
