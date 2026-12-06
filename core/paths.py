"""Writable runtime paths.

Android/Termux does not provide ``/tmp``. Hardcoding it makes plotting and
exports fail silently on phones. Use the platform temporary directory instead,
with a repository-local ``.tmp`` fallback for restricted environments.
"""

import os
import tempfile
from typing import Optional

_CACHE: Optional[str] = None


def get_temp_dir() -> str:
    """Return a writable temporary directory, creating it if needed."""
    global _CACHE
    if _CACHE and os.path.isdir(_CACHE):
        return _CACHE

    repository_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.getenv("DS_TMP_DIR"),
        tempfile.gettempdir(),
        os.path.join(repository_root, ".tmp"),
    ]

    for candidate in candidates:
        if not candidate:
            continue
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".write-test")
            with open(probe, "w", encoding="utf-8") as handle:
                handle.write("ok")
            os.remove(probe)
        except OSError:
            continue
        _CACHE = candidate
        return candidate

    raise RuntimeError("No writable temporary directory available")


def temp_path(filename: str) -> str:
    """Join ``filename`` onto the writable temporary directory."""
    return os.path.join(get_temp_dir(), filename)
