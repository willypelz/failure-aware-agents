"""Minimal .env loader (no extra dependency).

Reads KEY=VALUE lines. Variables already set in the shell are never
overwritten, and empty values are skipped, so an empty ANTHROPIC_API_KEY= line
cannot shadow an `ant auth login` sign-in.
"""
from __future__ import annotations

import os
from pathlib import Path


def load_env(path: Path) -> list[str]:
    """Load path into os.environ. Returns the names it set (never the values)."""
    if not path.exists():
        return []
    loaded = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
