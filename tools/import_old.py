"""One time: the songs analysed by the old single app (~/mixer_finder/data) into Postgres, files list from R2.

  python tools/import_old.py [old data dir]
A song is "ready" when the old app showed it, "held" (with the reason) when it was taken out to the queue.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mixer import db, store  # noqa: E402

OLD = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "mixer_finder" / "data"


def main() -> None:
    print("files in R2:", store.refresh())
    yt = {}
    try:
        yt = {tid: key.split(":", 1)[-1] for key, tid in json.loads((OLD / "youtube.json").read_text()).items()}
    except (OSError, ValueError):
        pass
    n = {"ready": 0, "held": 0, "skipped": 0}
    for d in sorted((OLD / "tracks").iterdir()):
        try:
            meta = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            n["skipped"] += 1
            continue
        vocal = (meta.get("vocal") or {}).get("present")
        done = (d / "puzzle.json").exists() and (d / "wave.json").exists() and ((d / "words.json").exists() or not vocal)
        held = d / "queued"
        if held.exists() or not done:
            reason = held.read_text().strip() if held.exists() else "not fully analysed"
            db.save_track(meta, yt.get(d.name), status="held", reason=reason)
            n["held"] += 1
        else:
            db.save_track(meta, yt.get(d.name))
            n["ready"] += 1
    print(n)


if __name__ == "__main__":
    main()
