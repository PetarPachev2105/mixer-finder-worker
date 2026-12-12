"""Files: Cloudflare R2 is the truth, this machine only keeps a cache. Same file in mixer-finder-server and mixer-finder-worker.

A path under audio.DATA maps to the R2 key "mixer/" + its relative path (data/tracks/<id>/vocals.flac ->
mixer/tracks/<id>/vocals.flac). Postgres table mixer_files lists what R2 has, so nobody asks R2 for that.
fetch() downloads a missing file, put() uploads one, trim() keeps heavy files under CACHE_GB.
Settings: R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, MIXER_BUCKET (mixer-finder), MIXER_CACHE_GB (2).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from . import audio, db, env

PREFIX = "mixer/"
HEAVY = (".flac", ".wav", ".mp3")
OLD = 1_000_000_000  # mtime of downloaded files (2001): "cache newer than source" checks stay true

_lock = threading.Lock()
_get_locks: dict[str, threading.Lock] = {}
_client = None
_trim_busy = False


def s3():
    global _client
    with _lock:
        if _client is None:
            import boto3
            from botocore.config import Config

            acc = env.get("R2_ACCOUNT_ID")
            _client = boto3.client("s3", endpoint_url=env.get("R2_ENDPOINT") or f"https://{acc}.r2.cloudflarestorage.com",
                                   aws_access_key_id=env.get("R2_ACCESS_KEY_ID"),
                                   aws_secret_access_key=env.get("R2_SECRET_ACCESS_KEY"), region_name="auto",
                                   config=Config(signature_version="s3v4", retries={"max_attempts": 8, "mode": "adaptive"},
                                                 max_pool_connections=32))
        return _client


def bucket() -> str:
    return env.get("MIXER_BUCKET", "mixer-finder")


def key_of(p: Path) -> str:
    return PREFIX + Path(os.path.abspath(p)).relative_to(audio.DATA.resolve()).as_posix()


def path_of(key: str) -> Path:
    return audio.DATA / key[len(PREFIX):]


# ---------------------------------------------------------------- what R2 has

_known: dict[str, tuple[float, dict[str, int]]] = {}  # song folder -> (when asked, {key: size})
TTL = 60.0


def _folder(k: str) -> str:
    parts = k.split("/")
    return "/".join(parts[:3]) + "/" if len(parts) > 3 and parts[1] == "tracks" else k.rsplit("/", 1)[0] + "/"


def sizes(k: str, fresh: bool = False) -> dict[str, int]:
    """What R2 has in the song folder of this key; asked once a minute per folder (the database can be far)."""
    f = _folder(k)
    hit = _known.get(f)
    if fresh or not hit or time.time() - hit[0] > TTL:
        hit = _known[f] = (time.time(), db.file_sizes(prefix=f))
    return hit[1]


def forget(k: str) -> None:
    _known.pop(_folder(k), None)


def in_cloud(p: Path) -> bool:
    k = key_of(p)
    return k in sizes(k)


def exists(p: Path) -> bool:
    return p.exists() or in_cloud(p)


def listdir(d: Path) -> list[str]:
    """Names of the files in a folder, here or in R2."""
    pre = key_of(d) + "/"
    names = {k[len(pre):] for k in sizes(pre + "x") if k.startswith(pre) and "/" not in k[len(pre):]}
    if d.exists():
        names |= {p.name for p in d.iterdir() if p.is_file() and not p.name.endswith(".part")}
    return sorted(names)


def refresh() -> int:
    """Rebuild the file list in Postgres from a listing of the bucket."""
    out, token = {}, None
    while True:
        kw = {"Bucket": bucket(), "Prefix": PREFIX}
        if token:
            kw["ContinuationToken"] = token
        r = s3().list_objects_v2(**kw)
        out.update({o["Key"]: o["Size"] for o in r.get("Contents", [])})
        if not r.get("IsTruncated"):
            break
        token = r["NextContinuationToken"]
    db.put_files(out)
    return len(out)


# ---------------------------------------------------------------- up and down

def put(p: Path) -> None:
    """Upload one file (skipped when R2 already has it with this size)."""
    k, n = key_of(p), p.stat().st_size
    if sizes(k).get(k) == n:
        return
    s3().upload_file(str(p), bucket(), k)
    if s3().head_object(Bucket=bucket(), Key=k)["ContentLength"] != n:
        raise RuntimeError(f"{k}: size differs after upload")
    db.put_files({k: n})
    sizes(k)[k] = n


def put_dir(d: Path) -> int:
    n = 0
    for p in sorted(d.rglob("*")):
        if p.is_file() and not p.name.endswith((".part", ".tmp")):
            put(p)
            n += 1
    return n


DOWNLOADS: dict[str, list] = {}  # R2 key -> [bytes so far, size, when it started]


def fetch(p: Path) -> Path:
    """The file on disk, downloaded from R2 first when it is not here. Marks it as just used."""
    if p.exists():
        _touch(p)
        return p
    k = key_of(p)
    if k not in sizes(k) and k not in sizes(k, fresh=True):
        return p  # not in R2 either: the caller fails as it would without R2
    with _lock:
        lk = _get_locks.setdefault(k, threading.Lock())
    with lk:
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".part")
            DOWNLOADS[k] = [0, sizes(k).get(k, 0), time.time()]  # shown in the page while it comes

            def got(n: int) -> None:
                DOWNLOADS[k][0] += n

            try:
                s3().download_file(bucket(), k, str(tmp), Callback=got)
            finally:
                DOWNLOADS.pop(k, None)
            tmp.replace(p)
            os.utime(p, (time.time(), OLD))
            trim_later()
    return p


def read_text(p: Path) -> str | None:
    p = fetch(p)
    return p.read_text() if p.exists() else None


def delete_prefix(d: Path) -> None:
    pre = key_of(d) + "/"
    keys = list(db.file_sizes(prefix=pre))
    for i in range(0, len(keys), 1000):
        s3().delete_objects(Bucket=bucket(), Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]]})
    db.drop_files(pre)
    forget(pre + "x")


def _touch(p: Path) -> None:
    try:
        os.utime(p, (time.time(), p.stat().st_mtime))
    except OSError:
        pass


# ---------------------------------------------------------------- keep the cache small

def heavy_files() -> list[Path]:
    return [p for p in audio.TRACKS.rglob("*") if p.is_file() and p.suffix in HEAVY]


def trim(limit_gb: float | None = None, log=print) -> dict:
    """Delete the least recently used heavy files until the cache is under the limit (uploading any R2 lacks)."""
    limit = float(limit_gb if limit_gb is not None else env.get("MIXER_CACHE_GB", "2")) * 1e9
    files = sorted(heavy_files(), key=lambda p: p.stat().st_atime)
    total = sum(p.stat().st_size for p in files)
    freed = 0
    for p in files:
        if total <= limit:
            break
        if time.time() - p.stat().st_atime < 600:
            continue  # in use right now
        n = p.stat().st_size
        try:
            put(p)
            p.unlink()
            total -= n
            freed += n
        except Exception as e:
            log(f"trim: {p}: {e}")
    return {"freed_gb": round(freed / 1e9, 2), "cache_gb": round(total / 1e9, 2)}


def trim_later() -> None:
    global _trim_busy
    with _lock:
        if _trim_busy:
            return
        _trim_busy = True

    def run():
        global _trim_busy
        try:
            trim()
        finally:
            _trim_busy = False
    threading.Thread(target=run, daemon=True).start()
