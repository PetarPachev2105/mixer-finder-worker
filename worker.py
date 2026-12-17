"""The worker: takes jobs from the Postgres queue one at a time, does the heavy work, puts the results in R2.

  python worker.py                  # runs forever
  python worker.py --once           # until the queue is empty
  python worker.py --kinds analyze,words
One process works on two songs at once: the graphics chip separates the next one while the processor analyses this
one (PIPELINE=0 turns it off; off by default on a bare processor). Run one per machine: two terminals fought.
Stopping: Ctrl+C once (or ./stop.sh, or SIGTERM) finishes the songs in hand and then stops;
Ctrl+C twice stops at once and puts those jobs back in the queue.
YouTube's bot check gives the job back and rests YouTube for 10 min, doubling to 2 h (see youtube.Blocked). Higher mixer_jobs.priority is taken first.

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
import queue
import shutil
import signal
import sys
import threading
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


def analyze_fetch(job: dict, progress, took: dict) -> dict:
    """The first half of an analyze job (YouTube and the separation, the graphics chip's part)."""
    a = job["args"]
    t = time.time()
    vid = None
    if a.get("query"):
        progress("Търся в YouTube…")
        info = youtube.lookup(a["query"])
        vid = info["key"].split(":", 1)[-1]
        tid = youtube.known(info["key"])
        if tid:
            m = audio.load_meta(tid)
            if m and m.get("version") == analyze.VERSION:
                return {"done": {"track": tid, "cached": True}}
        progress("Тегля от YouTube…")
        src = youtube.download(info, f"job{job['id']}")
        name = a.get("name") or info["title"]
    else:
        src = audio.UPLOADS / Path(a["upload"]).name
        progress("Тегля файла…")
        store.s3().download_file(store.bucket(), a["upload"], str(src))
        name = a.get("name") or src.stem
    took["download"] = time.time() - t
    t = time.time()
    try:
        tid = audio.file_id(src)
        _busy_wait(tid)  # the same song can come twice (two links): never two jobs on one folder
        d = audio.track_dir(tid)
        fresh = not d.exists()
        d.mkdir(parents=True, exist_ok=True)
        m = audio.load_meta(tid)
        if not (m and m.get("version") == analyze.VERSION):
            try:
                analyze.ensure_stems(src, tid, name, progress)
            except Exception:
                if fresh:
                    shutil.rmtree(d, ignore_errors=True)
                raise
    finally:
        src.unlink(missing_ok=True)
    took["separate"] = time.time() - t
    return {"tid": tid, "name": name, "vid": vid, "fresh": fresh}


def analyze_finish(job: dict, ctx: dict, progress, took: dict) -> dict:
    """The second half: beat, key, voice map, waves, words and the upload (the processor's part)."""
    if "done" in ctx:
        return ctx["done"]
    tid, a = ctx["tid"], job["args"]
    t = time.time()
    try:
        m = audio.load_meta(tid)
        if not (m and m.get("version") == analyze.VERSION):
            analyze.analyze_stems(tid, ctx["name"], progress)
        took["analysis"] = time.time() - t
        t = time.time()
        progress("Карта на гласа, вълни и думи…")
        finish_track(tid, ctx["vid"])
        took["words_upload"] = time.time() - t
    except Exception:
        if ctx["fresh"]:
            shutil.rmtree(audio.track_dir(tid), ignore_errors=True)
        raise
    if a.get("upload"):
        store.s3().delete_object(Bucket=store.bucket(), Key=a["upload"])
    return {"track": tid}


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


# Which half of the machine a job needs. One process runs a GPU job and a CPU job side by side, so the graphics chip
# separates the next song while the processor analyses this one (two terminals only fought over both).
GPU = {"analyze": analyze_fetch, "roformer": do_roformer, "voices": do_voices, "clean": do_clean}
CPU = {"analyze": analyze_finish, "words": do_words, "reanalyze": do_reanalyze}

_busy: set[str] = set()  # tracks the CPU half is working on
_busy_lock = threading.Lock()
_trim_lock = threading.Lock()
_inflight: dict[int, dict] = {}  # job id -> job, for "stop now"
_yt = {"until": 0.0, "wait": 0.0}  # YouTube pause after a block


def _busy_wait(tid: str) -> None:
    while True:
        with _busy_lock:
            if tid not in _busy:
                return
        time.sleep(1)


def _db(fn, *a, **k):
    """A queue write that must not be lost to one dropped connection (it cost whole songs before)."""
    for i in range(4):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 - psycopg.OperationalError and the like
            if i == 3:
                raise
            log(f"db: {type(e).__name__}: {str(e)[:120]}, again in {2 ** i}s")
            time.sleep(2 ** i)


def _progress(job: dict):
    def progress(msg: str) -> None:
        try:
            db.progress(job["id"], msg)
        except Exception as e:  # noqa: BLE001 - a progress line is not worth a song
            log(f"progress: {type(e).__name__}")
    return progress


def _trim() -> None:
    with _trim_lock:
        try:
            store.trim()
        except Exception as e:  # noqa: BLE001
            log(f"trim: {e}")


def _done(job: dict, res: dict, took: dict, t0: float) -> None:
    if took:
        res = {**res, "seconds": {k: round(v) for k, v in took.items()}}
    if job["track"] and job["args"].get("release"):  # a held song is fixed: back in the app
        _db(db.set_status, job["track"], "ready")
    _db(db.finish, job["id"], res)
    _inflight.pop(job["id"], None)
    log(f"job {job['id']} done in {time.time() - t0:.0f}s: {res}")


def _failed(job: dict, e: Exception) -> None:
    traceback.print_exc()
    msg = str(e) if isinstance(e, (ValueError, RuntimeError)) else f"{type(e).__name__}: {e}"
    _db(db.finish, job["id"], error=msg[:1000])
    _inflight.pop(job["id"], None)
    log(f"job {job['id']} FAILED: {msg[:200]}")


def _blocked(job: dict, e: Exception) -> None:
    """YouTube's bot check: the job goes back untouched and YouTube rests, doubling up to 2 hours."""
    _db(db.give_back, job["id"])
    _inflight.pop(job["id"], None)
    _yt["wait"] = min(max(_yt["wait"] * 2, 600.0), 7200.0)
    _yt["until"] = time.time() + _yt["wait"]
    log(f"job {job['id']} back in the queue: YouTube blocks this machine ({e}); no YouTube for {_yt['wait'] / 60:.0f} min")


def cpu_loop(q: queue.Queue) -> None:
    """The processor's half: takes what the GPU half handed over, one job at a time."""
    while True:
        item = q.get()
        if item is None:
            return
        job, ctx, took, t0 = item
        tid = ctx.get("tid") if isinstance(ctx, dict) else None
        try:
            res = CPU[job["kind"]](job, ctx, _progress(job), took) if job["kind"] == "analyze" \
                else CPU[job["kind"]](job, _progress(job))
            _done(job, res, took, t0)
        except Exception as e:  # noqa: BLE001
            try:
                _failed(job, e)
            except Exception as e2:  # noqa: BLE001 - the database is away: requeue_stale gives the job back later
                log(f"job {job['id']}: could not write the result ({type(e2).__name__})")
                _inflight.pop(job["id"], None)
        finally:
            if tid:
                with _busy_lock:
                    _busy.discard(tid)
            _trim()


def kinds_now(kinds: list[str]) -> list[str]:
    """While YouTube rests, analyze jobs stay in the queue (another machine may take them)."""
    if time.time() < _yt["until"]:
        return [k for k in kinds if k != "analyze"]
    return kinds


def run_one(kinds: list[str], q: queue.Queue | None) -> bool:
    """Claim one job and run its GPU half here; its CPU half goes to the other thread (or runs here too)."""
    ks = kinds_now(kinds)
    try:
        job = _db(db.claim, ks) if ks else None
    except Exception as e:  # noqa: BLE001 - no database for a while: try again on the next round
        log(f"claim: {type(e).__name__}: {str(e)[:120]}")
        time.sleep(30)
        return False
    if not job:
        return False
    t0 = time.time()
    took: dict = {}
    _inflight[job["id"]] = job
    log(f"job {job['id']} {job['kind']} {job['track'] or job['args']}")
    progress = _progress(job)
    kind = job["kind"]
    try:
        if kind in GPU:
            ctx = GPU[kind](job, progress, took) if kind == "analyze" else GPU[kind](job, progress)
            if kind == "analyze" and job["args"].get("query") and "done" not in ctx:
                _yt["wait"] = 0.0  # YouTube answers again
        else:
            ctx = {}
        if kind not in CPU:
            _done(job, ctx, took, t0)
            _trim()
            return True
        if ctx.get("tid"):
            with _busy_lock:
                _busy.add(ctx["tid"])
        if q is None:
            q2: queue.Queue = queue.Queue()
            q2.put((job, ctx, took, t0))
            q2.put(None)
            cpu_loop(q2)
        else:
            q.put((job, ctx, took, t0))
    except youtube.Blocked as e:
        _blocked(job, e)
    except Exception as e:  # noqa: BLE001
        try:
            _failed(job, e)
        except Exception as e2:  # noqa: BLE001
            log(f"job {job['id']}: could not write the result ({type(e2).__name__})")
            _inflight.pop(job["id"], None)
        _trim()
    return True


def pipelined() -> bool:
    """PIPELINE=1/0 forces it; by default on with a graphics chip (on a bare processor both halves share it)."""
    v = os.environ.get("PIPELINE", "auto")
    return v == "1" if v in ("0", "1") else audio.device() != "cpu"


def main() -> None:
    args = sys.argv[1:]
    kinds = KINDS
    for a in args:
        if a.startswith("--kinds="):
            kinds = a.split("=", 1)[1].split(",")
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    pipe = pipelined()
    log(f"worker {db.WORKER} on {audio.device()}{' (GPU and CPU halves side by side)' if pipe else ''}, "
        f"jobs: {', '.join(kinds)}")
    q: queue.Queue | None = queue.Queue(maxsize=1) if pipe else None
    cpu = threading.Thread(target=cpu_loop, args=(q,), daemon=True) if q else None
    if cpu:
        cpu.start()
    last = 0.0
    try:
        while not stopping():
            if time.time() - last > 300:
                try:
                    db.requeue_stale()
                except Exception as e:  # noqa: BLE001
                    log(f"requeue_stale: {type(e).__name__}")
                last = time.time()
            while q is not None and not q.empty() and not stopping():
                time.sleep(0.2)  # the CPU half has not taken the last one: at most one job in each half
            if stopping():
                break
            if not run_one(kinds, q):
                if "--once" in args and not _inflight and time.time() >= _yt["until"]:
                    break  # (while YouTube rests the analyze jobs are not done: wait for them)
                time.sleep(float(os.environ.get("POLL_SECONDS", "2")))
        if cpu:
            log("finishing the song in hand")
            q.put(None)
            while cpu.is_alive():
                cpu.join(0.5)
    except KeyboardInterrupt:
        for jid in list(_inflight):
            try:
                db.give_back(jid)
                log(f"job {jid} back in the queue")
            except Exception as e:  # noqa: BLE001
                log(f"job {jid}: {e}")
    log("stopped")


if __name__ == "__main__":
    main()
