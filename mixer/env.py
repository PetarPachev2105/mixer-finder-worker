"""Settings from the environment and from .env next to the code (never committed)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [ROOT / ".env", Path.home() / "atrim22" / "mashup-lab" / ".env"]  # the second one: the first keys he made
_done = False


def load() -> None:
    global _done
    if _done:
        return
    for f in FILES:
        if f.exists():
            for line in f.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
    _done = True


def get(key: str, default: str | None = None) -> str | None:
    load()
    v = os.environ.get(key)
    return v if v not in (None, "") else default
