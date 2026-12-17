"""Put failed jobs back in the queue, once each.

  python tools/retry.py                  # list the failed analyze jobs that look like a YouTube block
  python tools/retry.py --go             # and queue them again (one per link, none already done or waiting)
  python tools/retry.py --error="текст"  # other failures, by a piece of the error
Before 2026-12-17 a worker read YouTube's bot check as "this video is private" and failed the whole queue in
minutes. Run this once the worker has the fix, or it fails them again while YouTube still blocks it.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mixer import db  # noqa: E402

BLOCK = "частно или иска вход"

if __name__ == "__main__":
    pat = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--error=")), BLOCK)
    go = "--go" in sys.argv
    with db.conn() as c:
        rows = c.execute("""SELECT DISTINCT ON (f.kind, coalesce(f.track, ''), f.args->>'query')
                                   f.id, f.kind, f.track, f.args, f.priority
                              FROM mixer_jobs f
                             WHERE f.status = 'failed' AND f.error LIKE %s
                               AND NOT EXISTS (SELECT 1 FROM mixer_jobs o WHERE o.kind = f.kind
                                    AND o.track IS NOT DISTINCT FROM f.track
                                    AND o.args->>'query' IS NOT DISTINCT FROM f.args->>'query'
                                    AND o.status IN ('done', 'queued', 'running'))
                             ORDER BY f.kind, coalesce(f.track, ''), f.args->>'query', f.id DESC""",
                         (f"%{pat}%",)).fetchall()
        print(f"{len(rows)} failed job(s) to queue again" + ("" if go else " (add --go to do it)"))
        for r in rows:
            if go:
                c.execute("""UPDATE mixer_jobs SET status='queued', error=NULL, worker=NULL, started=NULL,
                               finished=NULL, progress=NULL, attempts=0 WHERE id=%s""", (r["id"],))
            print(r["id"], r["kind"], r["track"] or r["args"].get("query") or r["args"])
