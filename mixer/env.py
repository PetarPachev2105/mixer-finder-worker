"""Settings from the environment and from .env next to the code (never committed)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Own .env first, then one shared by all mixer-finder repos (~/Projects/mixer-finder/.env),
# then the first keys he made (only on the old Linux laptop).
FILES = [ROOT / ".env", ROOT.parent / ".env", Path.home() / "atrim22" / "mashup-lab" / ".env"]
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
