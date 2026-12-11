"""The worker: takes jobs from the Postgres queue one at a time, does the heavy work, puts the results in R2.

  python worker.py                  # runs forever
  python worker.py --once           # until the queue is empty
  python worker.py --kinds analyze,words
Stopping: Ctrl+C once (or ./stop.sh, or SIGTERM) finishes the song in hand and then stops;
Ctrl+C twice stops at once and puts that job back in the queue. Higher mixer_jobs.priority is taken first.

Jobs (table mixer_jobs, written by mixer-finder-server or tools/enqueue.py):
  analyze   {"query": link or "artist - song"} or {"upload": R2 key, "name": ...}: stems, beat grid, key,
            voice map, waves, words -> mixer/tracks/<id>/ in R2 and a row in mixer_tracks
  words     track: words.json (faster-whisper), always heard again
  any job with {"release": true} puts a held song back in the app when it succeeds
  roformer  track: the cleaner BS-RoFormer voice (vocals_rf.flac), then puzzle.json / venv.npy again,
            then the voices below
  voices    track: from vocals_rf.flac the main singer (lead_rf.flac) and both without echo
            (dvoc_rf.flac, dlead_rf.flac), so the puzzle only cuts and never waits for a clean job
  clean     {"items": [[track, [t0, t1], lead], ...]}: cleaned voice segments (tracks/<id>/clean/*.wav)
  reanalyze track: the analysis again from the stems (after the analysis code changed)
Nothing stays on this machine but a small cache (MIXER_CACHE_GB, default 2).
"""
from __future__ import annotations

import os
import signal
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from mixer import analyze, audio, clean, db, puzzle, store, youtube  # noqa: E402

KINDS = ["clean", "words", "analyze", "roformer", "voices", "reanalyze"]
STOP_FILE = ROOT / ".stop"  # ./stop.sh makes it: every worker in this folder stops after its song
_stop = {"asked": False}


def _on_signal(sig, frame) -> None:
    if sig == signal.SIGINT and _stop["asked"]:
        raise KeyboardInterrupt  # the second Ctrl+C: now
    _stop["asked"] = True
    log("stopping after this job (Ctrl+C again: stop now, the job goes back to the queue)")


def stopping() -> bool:
    return _stop["asked"] or STOP_FILE.exists()


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def finish_track(tid: str, youtube_id: str | None = None) -> dict:
    """Everything a track needs for the puzzle, then all of it into R2 and its row into Postgres."""
    meta = audio.load_meta(tid)
    puzzle.prep(tid)
    puzzle.waves(tid)
    if meta["vocal"]["present"]:
        puzzle.transcribe(tid)
    store.put_dir(audio.track_dir(tid))
    old = db.track(tid)
    db.save_track(meta, youtube_id, status=old["status"] if old else "ready", reason=old["reason"] if old else None)
    return meta


def do_analyze(job: dict, progress) -> dict:
    a = job["args"]
    vid = None
    if a.get("query"):
        progress("Търся в YouTube…")
        info = youtube.lookup(a["query"])
        vid = info["key"].split(":", 1)[-1]
        tid = youtube.known(info["key"])
        if tid:
            m = audio.load_meta(tid)
            if m and m.get("version") == analyze.VERSION:
                return {"track": tid, "cached": True}
        progress("Тегля от YouTube…")
        src = youtube.download(info, f"job{job['id']}")
        name = a.get("name") or info["title"]
    else:
        src = audio.UPLOADS / Path(a["upload"]).name
        progress("Тегля файла…")
        store.s3().download_file(store.bucket(), a["upload"], str(src))
        name = a.get("name") or src.stem
    try:
        meta = analyze.analyze_file(src, name, progress)
        progress("Карта на гласа, вълни и думи…")
        finish_track(meta["id"], vid)
    finally:
        src.unlink(missing_ok=True)
    if a.get("upload"):
        store.s3().delete_object(Bucket=store.bucket(), Key=a["upload"])
    return {"track": meta["id"]}


def do_words(job: dict, progress) -> dict:
    tid = job["track"]
    progress("Слушам думите…")
    puzzle.words_path(tid).unlink(missing_ok=True)  # always heard again (the language is detected each time)
    puzzle.transcribe(tid)
    store.put(puzzle.words_path(tid))
    db.bump(tid)
    return {"track": tid}


def do_roformer(job: dict, progress) -> dict:
    tid = job["track"]
    puzzle.run_roformer(tid, progress)
    d = audio.track_dir(tid)
    for f in ("puzzle.json", "venv.npy"):  # made from the old voice
        (d / f).unlink(missing_ok=True)
    puzzle.prep(tid)
    store.put_dir(d)
    db.bump(tid)
    try:
        made = clean.whole_song(tid, progress)
        store.put_dir(d)
    except Exception as e:  # noqa: BLE001 - the RoFormer voice is kept, the rest is tried again on its own
        log(f"voices of {tid} failed ({e}), queued again as a voices job")
        db.enqueue("voices", tid, priority=job.get("priority") or 0)
        made = []
    return {"track": tid, "voices": made}


def do_voices(job: dict, progress) -> dict:
    tid = job["track"]
    made = clean.whole_song(tid, progress)
    store.put_dir(audio.track_dir(tid))
    return {"track": tid, "voices": made}


def do_clean(job: dict, progress) -> dict:
    n = clean.run_items(job["args"].get("items") or [], progress)
    return {"cleaned": n}


def do_reanalyze(job: dict, progress) -> dict:
    tid = job["track"]
    analyze.reanalyze(tid, progress)
    d = audio.track_dir(tid)
    for f in ("puzzle.json", "wave.json"):
        (d / f).unlink(missing_ok=True)
    finish_track(tid)
    return {"track": tid}


DO = {"analyze": do_analyze, "words": do_words, "roformer": do_roformer, "clean": do_clean, "voices": do_voices,
      "reanalyze": do_reanalyze}


def run_one(kinds: list[str]) -> bool:
    job = db.claim(kinds)
    if not job:
        return False
    t0 = time.time()
    log(f"job {job['id']} {job['kind']} {job['track'] or job['args']}")

    def progress(msg: str) -> None:
        db.progress(job["id"], msg)

    try:
        res = DO[job["kind"]](job, progress)
        if job["track"] and job["args"].get("release"):  # a held song is fixed: back in the app
            db.set_status(job["track"], "ready")
        db.finish(job["id"], res)
        log(f"job {job['id']} done in {time.time() - t0:.0f}s: {res}")
    except Exception as e:
        traceback.print_exc()
        msg = str(e) if isinstance(e, (ValueError, RuntimeError)) else f"{type(e).__name__}: {e}"
        db.finish(job["id"], error=msg[:1000])
        log(f"job {job['id']} FAILED: {msg[:200]}")
    except KeyboardInterrupt:
        db.give_back(job["id"])
        log(f"job {job['id']} back in the queue")
        raise
    finally:
        try:
            store.trim()
        except Exception as e:
            log(f"trim: {e}")
    return True


def main() -> None:
    args = sys.argv[1:]
    kinds = KINDS
    for a in args:
        if a.startswith("--kinds="):
            kinds = a.split("=", 1)[1].split(",")
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    log(f"worker {db.WORKER} on {audio.device()}, jobs: {', '.join(kinds)}")
    last = 0.0
    try:
        while not stopping():
            if time.time() - last > 300:
                db.requeue_stale()
                last = time.time()
            if not run_one(kinds):
                if "--once" in args:
                    return
                time.sleep(float(os.environ.get("POLL_SECONDS", "2")))
    except KeyboardInterrupt:
        pass
    log("stopped")


if __name__ == "__main__":
    main()
