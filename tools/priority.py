"""Move queued jobs to the front (or back) of the queue.

  python tools/priority.py 123            # job 123 next (priority 100)
  python tools/priority.py <track id> 50  # every queued job of that song
  python tools/priority.py 123 0          # back to normal
Workers take the highest priority first; the app's own requests come in at 10, bulk work at 0.
A running job is not stopped: the urgent one starts as soon as a worker finishes its song.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mixer import db  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    n = db.set_priority(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)
    print(f"{n} queued job(s) changed" if n else "no queued job with that id")
