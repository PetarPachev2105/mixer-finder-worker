"""Put songs in the queue for the worker.

  python tools/enqueue.py "https://www.youtube.com/watch?v=..." "Artist - Song" ...
  python tools/enqueue.py --file links.txt          # one link or name per line
  python tools/enqueue.py --held                    # the songs taken out of the app, analysed again
Songs already analysed (same YouTube video) are skipped by the worker in seconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mixer import db  # noqa: E402


def main() -> None:
    args = sys.argv[1:]
    queries: list[str] = []
    if "--held" in args:
        for t in db.tracks("held"):
            print(db.enqueue("reanalyze", t["id"]), "reanalyze", t["name"])
        return
    if "--file" in args:
        f = Path(args[args.index("--file") + 1])
        queries += [l.strip() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]
        args = [a for a in args if a not in ("--file", str(f))]
    queries += args
    for q in queries:
        print(db.enqueue("analyze", None, {"query": q}, dedupe=False), q)


if __name__ == "__main__":
    main()
