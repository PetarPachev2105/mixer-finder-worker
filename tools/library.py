"""A list of YouTube links for mashups: the most watched Bulgarian songs and the world's biggest hits.

  .venv/bin/python library.py               # writes _Библиотека/списък.csv and линкове.txt, downloads nothing

Bulgarian: the most viewed videos of the big label channels. World: Wikipedia's 100 most streamed songs on Spotify.
The songs are downloaded and analysed later, on the DigitalOcean server.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from mixer import youtube  # noqa: E402

LIB = Path.home() / "Downloads" / "Машъпи" / "_Библиотека"
LIST = LIB / "списък.csv"
FIELDS = ["list", "source", "title", "views", "duration", "url"]
LINKS = LIB / "линкове.txt"

BG_CHANNELS = {  # label -> channel id
    "Планета": "UCffdZGxiVRy3i9EaZF4m0wA",
    "Ара": "UCD_iD0z-Xo45Nh0MSMgBgqQ",
    "Virginia": "UCEMx_KQKPONl6Vv65lwMziA",
    "Monte": "UCYb2YTEflB-ydgqapdaUrcw",
    "Capital": "UC8ftM8eQ2YKx0VxX9DwrzlQ",
}
PER_CHANNEL = 60
NOT_SONG = re.compile(r"\bmix\b|микс|\blive\b|на живо|karaoke|караоке|teaser|тийзър|trailer|backstage|"
                      r"making of|интервю|interview|reaction|концерт|concert|megamix|non ?stop|"
                      r"best of|\d+ (песни|хита)|compilation|playlist|full album", re.I)


def ytdlp(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", *youtube._js_runtime(), *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def bg_songs() -> list[dict]:
    out = []
    for label, cid in BG_CHANNELS.items():
        r = ytdlp(["--flat-playlist", "--print", "%(view_count)s\t%(duration)s\t%(id)s\t%(title)s",
                   f"https://www.youtube.com/channel/{cid}/videos"])
        rows = []
        for line in r.stdout.splitlines():
            v, d, vid, title = (line.split("\t", 3) + ["", "", "", ""])[:4]
            if not v.isdigit() or not d.replace(".", "").isdigit():
                continue
            d = float(d)
            if not 100 <= d <= 420 or NOT_SONG.search(title):
                continue
            rows.append({"list": "БГ", "source": label, "id": vid, "title": title, "views": int(v), "duration": int(d)})
        rows.sort(key=lambda x: -x["views"])
        out += rows[:PER_CHANNEL]
        print(f"{label}: {len(rows)} songs, taking {min(len(rows), PER_CHANNEL)}", flush=True)
    return out


def _plain(w: str) -> str:
    w = re.sub(r"<ref[^>]*/>|<ref.*?</ref>", "", w, flags=re.S)
    w = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", w)
    w = re.sub(r"\{\{[^}]*\}\}", "", w)
    return re.sub(r"\s+", " ", w.replace('"', "")).strip()


def world_songs() -> list[dict]:
    url = ("https://en.wikipedia.org/w/api.php?action=parse&page=List_of_Spotify_streaming_records"
           "&prop=wikitext&format=json&section=1")
    req = urllib.request.Request(url, headers={"User-Agent": "mixer-finder/0.1"})
    w = json.loads(urllib.request.urlopen(req, timeout=30).read())["parse"]["wikitext"]["*"]
    songs = []
    for row in w.split("\n|-")[1:]:
        m = re.search(r'!\s*scope="row"\s*\|\s*(.+)', row)
        if not m:
            continue
        song = _plain(m.group(1))
        rest = row[m.end():].lstrip("\n")
        art = rest.split("||")[0]
        art = _plain(art.split("|", 1)[1] if art.startswith("|") and "style=" in art else art.lstrip("| "))
        art = re.sub(r"^style=[^|]*\|\s*", "", art)
        if song and art:
            songs.append((song, art))
    out = []
    for song, art in songs[:100]:
        r = ytdlp(["--flat-playlist", "--print", "%(view_count)s\t%(duration)s\t%(id)s\t%(title)s",
                   f"ytsearch1:{art} - {song} official audio"], timeout=60)
        line = r.stdout.strip().splitlines()[:1]
        if not line:
            print("not found:", art, "-", song, flush=True)
            continue
        v, d, vid, title = (line[0].split("\t", 3) + ["", "", "", ""])[:4]
        out.append({"list": "Свят", "source": "Spotify топ 100", "id": vid, "title": f"{art} - {song}",
                    "views": int(v) if v.isdigit() else 0, "duration": int(float(d)) if d.replace(".", "").isdigit() else 0})
        print(f"{len(out)}/100 {art} - {song}  ->  {title}", flush=True)
    return out


def write_list(rows: list[dict]) -> None:
    LIB.mkdir(parents=True, exist_ok=True)
    tmp = LIST.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in FIELDS})
    tmp.replace(LIST)
    LINKS.write_text("".join(r["url"] + "\n" for r in rows))


def build_list() -> list[dict]:
    rows, seen = [], set()
    for r in bg_songs() + world_songs():
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        r["url"] = f"https://www.youtube.com/watch?v={r['id']}"
        rows.append(r)
    write_list(rows)
    print(f"{len(rows)} songs in {LIST}")
    return rows


if __name__ == "__main__":
    build_list()
