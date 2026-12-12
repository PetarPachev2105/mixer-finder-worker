"""Postgres: the songs, the job queue and the list of files in R2. The same file lives in mixer-finder-server and mixer-finder-worker.

DATABASE_URL or DB_HOST/DB_PORT/DB_USERNAME/DB_PASSWORD/DB_DATABASE/DB_SSLMODE (DigitalOcean), else the local server. Tables are created on first use.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from . import env

SCHEMA = """
CREATE TABLE IF NOT EXISTS mixer_tracks (
    id        text PRIMARY KEY,               -- 16 hex: hash of the source file
    name      text NOT NULL,
    youtube   text,                           -- video id when it came from YouTube
    status    text NOT NULL DEFAULT 'ready',  -- ready | held (taken out, see reason)
    reason    text,
    version   int,                            -- analysis version of meta.json
    duration  real, bpm real, key text, meter text, vocal boolean,
    rev       int NOT NULL DEFAULT 1,         -- bumped on every change, so caches know to reload
    updated   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS mixer_tracks_youtube ON mixer_tracks (youtube);
CREATE TABLE IF NOT EXISTS mixer_jobs (
    id        bigserial PRIMARY KEY,
    kind      text NOT NULL,                  -- analyze | words | roformer | clean
    track     text,                           -- track id (none for analyze: it makes the track)
    args      jsonb NOT NULL DEFAULT '{}',
    status    text NOT NULL DEFAULT 'queued', -- queued | running | done | failed
    progress  text,
    result    jsonb,
    error     text,
    attempts  int NOT NULL DEFAULT 0,
    priority  int NOT NULL DEFAULT 0,         -- higher first: 10 a person waits in the app, 0 bulk work
    worker    text,
    created   timestamptz NOT NULL DEFAULT now(),
    started   timestamptz,
    finished  timestamptz
);
ALTER TABLE mixer_jobs ADD COLUMN IF NOT EXISTS priority int NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS mixer_jobs_open ON mixer_jobs (status, id);
CREATE TABLE IF NOT EXISTS mixer_files (
    key       text PRIMARY KEY,               -- R2 key, e.g. mixer/tracks/<id>/vocals.flac
    size      bigint NOT NULL,
    updated   timestamptz NOT NULL DEFAULT now()
);
"""
_ready = False
WORKER = os.environ.get("WORKER_ID") or f"{socket.gethostname()}-{os.getpid()}"  # one per terminal
URGENT = 10  # priority of jobs a person waits for in the app; bulk work from tools/ stays at 0


# TCP keepalives: a home router or a sleeping laptop drops a quiet connection; these keep it open and notice when not
KEEPALIVE = {"keepalives": 1, "keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 3}


def conninfo() -> str:
    """The DB_* settings DigitalOcean gives, or DATABASE_URL, or the local server."""
    from psycopg.conninfo import make_conninfo

    if os.environ.get("DB_HOST"):
        return make_conninfo(host=os.environ["DB_HOST"], port=os.environ.get("DB_PORT", "5432"),
                             user=os.environ.get("DB_USERNAME"), password=os.environ.get("DB_PASSWORD"),
                             dbname=os.environ.get("DB_DATABASE", "defaultdb"),
                             sslmode=os.environ.get("DB_SSLMODE", "require"), connect_timeout=10, **KEEPALIVE)
    if os.environ.get("DATABASE_URL"):
        return make_conninfo(os.environ["DATABASE_URL"], connect_timeout=10, **KEEPALIVE)
    return "postgresql:///postgres"


_local = threading.local()  # one open connection per thread: a new TLS connection to a managed database costs ~1 s
IDLE = 60.0  # a connection quiet for longer (the worker during a song) is opened again: the network may have dropped it


@contextmanager
def conn():
    global _ready
    env.load()
    c = getattr(_local, "c", None)
    if c is not None and time.time() - getattr(_local, "used", 0.0) > IDLE:
        c.close()
    if c is None or c.closed or c.broken:
        c = _local.c = psycopg.connect(conninfo(), row_factory=dict_row, autocommit=True)
    _local.used = time.time()
    if not _ready:
        c.execute(SCHEMA)
        _ready = True
    try:
        yield c
    except psycopg.OperationalError:
        c.close()  # dropped by the server: the next call opens a new one
        raise


# ---------------------------------------------------------------- tracks

def save_track(meta: dict, youtube: str | None = None, status: str = "ready", reason: str | None = None) -> None:
    label = lambda v: v.get("label") if isinstance(v, dict) else v  # noqa: E731
    key, meter = label(meta.get("key")), label(meta.get("meter"))
    with conn() as c:
        c.execute("""INSERT INTO mixer_tracks (id, name, youtube, status, reason, version, duration, bpm, key, meter, vocal)
                     VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                     ON CONFLICT (id) DO UPDATE SET name=EXCLUDED.name, youtube=COALESCE(EXCLUDED.youtube, mixer_tracks.youtube),
                       status=EXCLUDED.status, reason=EXCLUDED.reason, version=EXCLUDED.version, duration=EXCLUDED.duration,
                       bpm=EXCLUDED.bpm, key=EXCLUDED.key, meter=EXCLUDED.meter, vocal=EXCLUDED.vocal,
                       rev=mixer_tracks.rev+1, updated=now()""",
                  (meta["id"], meta["name"], youtube, status, reason, meta.get("version"), meta.get("duration"),
                   meta.get("bpm"), key, meter, bool((meta.get("vocal") or {}).get("present"))))


def set_status(tid: str, status: str, reason: str | None = None) -> None:
    with conn() as c:
        c.execute("UPDATE mixer_tracks SET status=%s, reason=%s, rev=rev+1, updated=now() WHERE id=%s", (status, reason, tid))


def bump(tid: str) -> None:
    with conn() as c:
        c.execute("UPDATE mixer_tracks SET rev = rev + 1, updated = now() WHERE id = %s", (tid,))


def track(tid: str) -> dict | None:
    with conn() as c:
        return c.execute("SELECT * FROM mixer_tracks WHERE id = %s", (tid,)).fetchone()


def tracks(status: str | None = "ready") -> list[dict]:
    with conn() as c:
        if status:
            return c.execute("SELECT * FROM mixer_tracks WHERE status = %s ORDER BY updated DESC", (status,)).fetchall()
        return c.execute("SELECT * FROM mixer_tracks ORDER BY updated DESC").fetchall()


BUSY = ("analyze", "reanalyze", "words")  # while one of these is open the song's files are being remade


def ready_tracks() -> list[dict]:
    """Songs the app may offer: ready, and not in the middle of being analysed again (a RoFormer job does not count:
    the song works as it is until the cleaner voice is in)."""
    with conn() as c:
        return c.execute("""SELECT t.* FROM mixer_tracks t WHERE t.status = 'ready' AND NOT EXISTS
                              (SELECT 1 FROM mixer_jobs j WHERE j.track = t.id AND j.status IN ('queued','running')
                               AND j.kind = ANY(%s))
                            ORDER BY t.updated DESC""", (list(BUSY),)).fetchall()


def by_youtube(vid: str) -> dict | None:
    with conn() as c:
        return c.execute("SELECT * FROM mixer_tracks WHERE youtube = %s LIMIT 1", (vid,)).fetchone()


def delete_track(tid: str) -> None:
    with conn() as c:
        c.execute("DELETE FROM mixer_tracks WHERE id = %s", (tid,))


# ---------------------------------------------------------------- jobs

def enqueue(kind: str, track: str | None = None, args: dict | None = None, dedupe: bool = True,
            priority: int = 0) -> int:
    """Queue a job; with dedupe an open job of the same kind for the same track is reused (and raised to priority)."""
    with conn() as c:
        if dedupe and track:
            j = c.execute("SELECT id FROM mixer_jobs WHERE kind=%s AND track=%s AND status IN ('queued','running')",
                          (kind, track)).fetchone()
            if j:
                c.execute("UPDATE mixer_jobs SET priority = GREATEST(priority, %s) WHERE id=%s", (priority, j["id"]))
                return j["id"]
        return c.execute("INSERT INTO mixer_jobs (kind, track, args, priority) VALUES (%s,%s,%s,%s) RETURNING id",
                         (kind, track, json.dumps(args or {}), priority)).fetchone()["id"]


def set_priority(ref: str, priority: int) -> int:
    """A queued job by its id, or every queued job of a track by the track id: number of jobs changed."""
    with conn() as c:
        if ref.isdigit():
            return c.execute("UPDATE mixer_jobs SET priority=%s WHERE id=%s AND status='queued'",
                             (priority, int(ref))).rowcount
        return c.execute("UPDATE mixer_jobs SET priority=%s WHERE track=%s AND status='queued'",
                         (priority, ref)).rowcount


def job(jid: int) -> dict | None:
    with conn() as c:
        return c.execute("SELECT * FROM mixer_jobs WHERE id = %s", (jid,)).fetchone()


def queue_status() -> dict:
    """What the workers do now and what waits, for the page's status strip."""
    with conn() as c:
        running = c.execute("""SELECT j.id, j.kind, j.worker, j.progress, j.priority,
                                      extract(epoch FROM now() - j.started) AS secs,
                                      coalesce(t.name, j.args->>'name', j.args->>'query') AS name
                               FROM mixer_jobs j LEFT JOIN mixer_tracks t ON t.id = j.track
                               WHERE j.status = 'running' ORDER BY j.started""").fetchall()
        queued = c.execute("""SELECT kind, count(*) AS n, count(*) FILTER (WHERE priority >= %s) AS urgent
                              FROM mixer_jobs WHERE status = 'queued' GROUP BY kind""", (URGENT,)).fetchall()
        row = c.execute("""SELECT extract(epoch FROM now() - max(greatest(started, finished))) AS idle,
                                  count(*) FILTER (WHERE status = 'failed' AND finished > now() - interval '1 day') AS failed
                           FROM mixer_jobs""").fetchone()
    return {"running": [{**r, "secs": round(float(r["secs"] or 0))} for r in running],
            "queued": {r["kind"]: {"n": r["n"], "urgent": r["urgent"]} for r in queued},
            "idle_secs": round(float(row["idle"] or 0)), "failed_today": row["failed"]}


def open_jobs(kind: str, track: str | None = None) -> list[dict]:
    with conn() as c:
        if track:
            return c.execute("SELECT * FROM mixer_jobs WHERE kind=%s AND track=%s AND status IN ('queued','running')",
                             (kind, track)).fetchall()
        return c.execute("SELECT * FROM mixer_jobs WHERE kind=%s AND status IN ('queued','running')", (kind,)).fetchall()


def claim(kinds: list[str]) -> dict | None:
    with conn() as c:
        with c.transaction():
            j = c.execute("""SELECT * FROM mixer_jobs WHERE status='queued' AND kind = ANY(%s)
                             ORDER BY priority DESC, CASE kind WHEN 'clean' THEN 0 WHEN 'words' THEN 1 ELSE 2 END, id
                             FOR UPDATE SKIP LOCKED LIMIT 1""", (kinds,)).fetchone()
            if not j:
                return None
            c.execute("UPDATE mixer_jobs SET status='running', attempts=attempts+1, worker=%s, started=now() WHERE id=%s",
                      (WORKER, j["id"]))
            return j


def progress(jid: int, msg: str) -> None:
    with conn() as c:
        c.execute("UPDATE mixer_jobs SET progress=%s WHERE id=%s", (msg, jid))


def give_back(jid: int) -> None:
    """The worker was stopped in the middle: the job goes back to the queue now, not after requeue_stale's 2 hours."""
    with conn() as c:
        c.execute("""UPDATE mixer_jobs SET status='queued', worker=NULL, started=NULL, progress=NULL,
                       attempts=GREATEST(attempts - 1, 0) WHERE id=%s AND status='running'""", (jid,))


def finish(jid: int, result: dict | None = None, error: str | None = None) -> None:
    with conn() as c:
        c.execute("UPDATE mixer_jobs SET status=%s, result=%s, error=%s, finished=now() WHERE id=%s",
                  ("failed" if error else "done", json.dumps(result) if result is not None else None, error, jid))


def requeue_stale(minutes: int = 120) -> None:
    """Jobs of a worker that died: back in the queue (at most 3 tries)."""
    with conn() as c:
        c.execute("""UPDATE mixer_jobs SET status = CASE WHEN attempts >= 3 THEN 'failed' ELSE 'queued' END,
                       error = CASE WHEN attempts >= 3 THEN 'worker stopped 3 times' ELSE error END
                     WHERE status='running' AND started < now() - make_interval(mins => %s)""", (minutes,))


# ---------------------------------------------------------------- files in R2

def file_sizes(keys: list[str] | None = None, prefix: str | None = None) -> dict[str, int]:
    with conn() as c:
        if keys is not None:
            rows = c.execute("SELECT key, size FROM mixer_files WHERE key = ANY(%s)", (keys,)).fetchall()
        else:
            rows = c.execute("SELECT key, size FROM mixer_files WHERE key LIKE %s", ((prefix or "") + "%",)).fetchall()
    return {r["key"]: r["size"] for r in rows}


def put_files(sizes: dict[str, int]) -> None:
    if not sizes:
        return
    with conn() as c:
        with c.cursor() as cur:
            cur.executemany("""INSERT INTO mixer_files (key, size) VALUES (%s,%s)
                               ON CONFLICT (key) DO UPDATE SET size=EXCLUDED.size, updated=now()""", list(sizes.items()))


def drop_files(prefix: str) -> None:
    with conn() as c:
        c.execute("DELETE FROM mixer_files WHERE key LIKE %s", (prefix + "%",))
