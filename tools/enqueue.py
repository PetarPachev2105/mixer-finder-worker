"""Put songs in the queue for the worker.

  python tools/enqueue.py "https://www.youtube.com/watch?v=..." "Artist - Song" ...
  python tools/enqueue.py --file links.txt          # one link or name per line
  python tools/enqueue.py --held                    # fix the songs taken out of the app (words / analysis)
  python tools/enqueue.py --roformer                # the cleaner RoFormer voice for every song that lacks it
  add --priority=N to any of them to go before the rest (the app's requests are 10, default 0)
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
    pr = 0
    for a in [a for a in args if a.startswith("--priority=")]:
        pr = int(a.split("=", 1)[1])
        args.remove(a)
    queries: list[str] = []
    if "--held" in args:
        for t in db.tracks("held"):
            r = t["reason"] or ""
            if r.startswith("думите"):  # words heard as Bulgarian: hear them again in their own language
                print(db.enqueue("words", t["id"], {"release": True}, priority=pr), "words", t["name"])
            elif r.startswith("не е анализирана"):
                print(db.enqueue("reanalyze", t["id"], {"release": True}, priority=pr), "reanalyze", t["name"])
            else:
                print("left held:", r, "|", t["name"])
        return
    if "--roformer" in args:
        have = {k.split("/")[2] for k in db.file_sizes(prefix="mixer/tracks/") if k.endswith("/vocals_rf.flac")}
        for t in db.tracks("ready") + db.tracks("held"):
            if t["id"] not in have and (t["vocal"] or t["vocal"] is None):
                print(db.enqueue("roformer", t["id"], priority=pr), "roformer", t["name"])
        return
    if "--file" in args:
        f = Path(args[args.index("--file") + 1])
        queries += [l.strip() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]
        args = [a for a in args if a not in ("--file", str(f))]
    queries += args
    for q in queries:
        print(db.enqueue("analyze", None, {"query": q}, dedupe=False, priority=pr), q)


if __name__ == "__main__":
    main()
