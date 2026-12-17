"""Fetch a song's audio from YouTube (a link, or a search by name) with yt-dlp."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import audio, env

MAX_SEC = 15 * 60
_lock = threading.Lock()


def _js_runtime() -> list[str]:
    """yt-dlp needs a JavaScript runtime for YouTube; use whatever this machine has."""
    for name in ("deno", "node", "bun"):
        p = shutil.which(name)
        if p:
            return ["--js-runtimes", f"{name}:{p}"]
    nodes = sorted((Path.home() / ".nvm" / "versions" / "node").glob("*/bin/node"))
    return ["--js-runtimes", f"node:{nodes[-1]}"] if nodes else []


class Blocked(Exception):
    """YouTube stopped this machine for a while (the bot check, 429): the video is fine, the job waits."""


# YouTube's answers when it throttles an address; they say nothing about the video
BLOCKED = ("not a bot", "confirm you’re not", "confirm you're not", "http error 429", "too many requests",
           "rate-limit", "rate limit", "try again later")  # not "sign in to confirm": "...your age" is a real refusal


def _cookies() -> list[str]:
    """Optional: YTDLP_COOKIES (a cookies.txt) or YTDLP_COOKIES_FROM_BROWSER (chrome, safari, firefox)."""
    f = env.get("YTDLP_COOKIES")
    if f:
        return ["--cookies", f]
    b = env.get("YTDLP_COOKIES_FROM_BROWSER")
    return ["--cookies-from-browser", b] if b else []


def _ytdlp(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--no-playlist", "--playlist-items", "1", *_js_runtime(),
           *_cookies(), *args]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              start_new_session=True)
    except subprocess.TimeoutExpired:
        raise ValueError("YouTube не отговори навреме. Опитай пак.")


def _explain(stderr: str) -> str:
    low = stderr.lower()
    print("yt-dlp:", stderr.strip()[-600:])
    if any(b in low for b in BLOCKED):
        raise Blocked(stderr.strip().splitlines()[-1][:300] if stderr.strip() else "blocked")
    if "private video" in low or "sign in" in low or "confirm your age" in low or "age-restricted" in low:
        return "Това видео е частно или иска вход в YouTube и не мога да го изтегля."
    if "unavailable" in low or "removed" in low or "not available" in low:
        return "Видеото не е достъпно (изтрито е или е блокирано за тази държава)."
    if "unsupported url" in low or "is not a valid url" in low:
        return "Това не прилича на линк към видео."
    if "name or service not known" in low or "temporary failure" in low or "timed out" in low:
        return "Няма връзка с YouTube. Провери интернета."
    return "Не успях да изтегля това от YouTube. Ако се повтаря с всяко видео, обнови yt-dlp: .venv/bin/pip install -U yt-dlp"


def target(query: str) -> str:
    q = query.strip()
    if not q:
        raise ValueError("Постави линк или напиши име на песен.")
    if re.match(r"^https?://", q, re.I):
        return q
    if re.match(r"^(www\.|m\.|music\.)?(youtube\.com|youtu\.be)/", q, re.I):
        return "https://" + q
    return f"ytsearch1:{q}"


def lookup(query: str) -> dict:
    """Resolve a link or a search to one video: {key, title, duration, url}."""
    out = _ytdlp(["--skip-download", "--dump-single-json", target(query)], timeout=60)
    if out.returncode != 0:
        raise ValueError(_explain(out.stderr))
    try:
        d = json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ValueError("Не успях да изтегля това от YouTube.")
    if d.get("_type") == "playlist":
        entries = [e for e in d.get("entries") or [] if e]
        if not entries:
            raise ValueError("Не намерих такава песен в YouTube.")
        d = entries[0]
    if d.get("is_live") or d.get("live_status") in ("is_live", "is_upcoming"):
        raise ValueError("Това е предаване на живо, не песен.")
    dur = d.get("duration") or 0
    if dur > MAX_SEC:
        raise ValueError(f"Видеото е {dur / 60:.0f} минути, твърде дълго за една песен (до 15 мин).")
    return {
        "key": f"{d.get('extractor_key', 'x')}:{d['id']}",
        "title": d.get("title") or d["id"],
        "duration": dur,
        "url": d.get("webpage_url") or target(query),
    }


def download(info: dict, stem: str) -> Path:
    """Download the best audio of a looked-up video to data/uploads/<stem>.<ext>."""
    for attempt in range(3):  # YouTube answers a fresh stream link with 403 now and then; the next try passes
        out = _ytdlp(
            ["-f", "bestaudio/best", "--max-filesize", "300M", "-o", str(audio.UPLOADS / f"{stem}.%(ext)s"),
             "--print", "after_move:filepath", "--no-simulate", info["url"]],
            timeout=600,
        )
        if out.returncode == 0 or "http error 403" not in out.stderr.lower():
            break
        time.sleep(3 * (attempt + 1))
    lines = [l for l in out.stdout.strip().splitlines() if l.strip()]
    if out.returncode != 0 or not lines or not Path(lines[-1]).exists():
        raise ValueError(_explain(out.stderr))
    return Path(lines[-1])


def known(key: str) -> str | None:
    """Track id of a video that was already analysed (key "Youtube:<id>")."""
    from . import db

    t = db.by_youtube(key.split(":", 1)[-1])
    return t["id"] if t else None
