"""Cleaner voices for the puzzle, only where they are used.

A whole song through BS-RoFormer takes about an hour on this CPU, a 10 s line about a minute and a
half, so only the placed lines are cleaned (and the host's music under them):
  voc  - BS-RoFormer voice of the record around a guest line (less music and hiss than demucs)
  lead - that voice through the Mel-RoFormer karaoke model: the main singer only, no backing voices
  inst - BS-RoFormer music of the host record under a guest line (less of the host's voice left in it)
  dvoc / dlead - voc / lead with the echo and room taken out by UVR-DeEcho-DeReverb (a quarter kept)
One model at a time, in a separate low-priority process, results cached per segment.
"""
from __future__ import annotations

import json
import math
import os
import sys
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio, store

SR = audio.SR
SEP = Path(os.environ.get("MIXER_SEP") or Path.home() / ".cache/atrim22-mix")  # audio-separator models (+ its own venv here)
BIN = SEP / "sepvenv/bin/python" if (SEP / "sepvenv/bin/python").exists() else Path(sys.executable)
MODELS = SEP / "models"
VOCALS_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
LEAD_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODEL = "UVR-DeEcho-DeReverb.pth"
KEEP_ROOM = 0.25  # a quarter of the guest's own echo stays, bone dry sounds pasted on
WORKER = Path(__file__).with_name("clean_worker.py")
HEADROOM = 0.5  # the separator rescales loud files; feeding it at -6 dB keeps levels exact
PAD = 0.6


def available() -> bool:
    return BIN.exists() and (MODELS / VOCALS_MODEL).exists()


def segment(t0: float, t1: float) -> tuple[float, float]:
    """Padded, rounded to half seconds so nearby requests share a file."""
    return max(0.0, math.floor((t0 - PAD) * 2) / 2), math.ceil((t1 + PAD) * 2) / 2


def _dir(tid: str) -> Path:
    d = audio.track_dir(tid) / "clean"
    d.mkdir(parents=True, exist_ok=True)
    return d


def path(tid: str, kind: str, seg: tuple[float, float]) -> Path:
    return _dir(tid) / f"{kind}_{seg[0]:.1f}_{seg[1]:.1f}.wav"


def find(tid: str, kind: str, t0: float, t1: float) -> tuple[Path, float] | None:
    """A cleaned file covering [t0, t1] and the source time where it starts."""
    d = audio.track_dir(tid) / "clean"
    for n in store.listdir(d):
        if not (n.startswith(kind + "_") and n.endswith(".wav")):
            continue
        _, a, b = n[:-4].split("_")
        if float(a) <= t0 + 1e-6 and float(b) >= t1 - 1e-6:
            return store.fetch(d / n), float(a)
    return None


# ---------------------------------------------------------------- one job of segments

def dereverb_available() -> bool:
    return (MODELS / DEREVERB_MODEL).exists()


def _needed(tid: str, seg: tuple[float, float], lead: bool) -> bool:
    if not store.exists(path(tid, "voc", seg)):
        return True
    if lead and not store.exists(path(tid, "lead", seg)):
        return True
    return dereverb_available() and not store.exists(path(tid, "dlead" if lead else "dvoc", seg))


def run_items(items: list, progress=lambda m: None) -> int:
    """Clean these segments [(track, [t0, t1], lead), ...] six at a time and upload the results. Returns how many."""
    todo = [(t, tuple(seg), bool(lead)) for t, seg, lead in items]
    todo = [k for k in dict.fromkeys(todo) if _needed(*k)]
    for i in range(0, len(todo), 6):
        progress(f"Чистя гласа… остават {len(todo) - i}")
        batch = todo[i:i + 6]
        _do(batch)
        for tid in {k[0] for k in batch}:
            store.put_dir(_dir(tid))
    return len(todo)


def _run(model: str, files: list[Path], out: Path) -> dict[str, list[str]]:
    cmd = ["nice", "-n", "10", str(BIN), "-I", str(WORKER), model, str(MODELS), str(out), *map(str, files)]
    r = subprocess.run(cmd, capture_output=True, text=True, start_new_session=True)
    res = {}
    for line in r.stdout.splitlines():
        if line.startswith("{"):
            j = json.loads(line)
            res[j["in"]] = j["out"]
    if r.returncode != 0 and not res:
        raise RuntimeError(r.stderr[-400:])
    return res


def _loop() -> None:
    while True:
        with _lock:
            batch = list(_want)[:6]
            _state.update(busy=bool(batch), left=len(_want))
        if not batch:
            return
        try:
            _do(batch)
            with _lock:
                _state["error"] = None
        except Exception as e:  # noqa: BLE001 - shown in the page, demucs is used meanwhile
            import traceback

            traceback.print_exc()
            with _lock:
                _state["error"] = str(e)[:200]
                for k in batch:
                    _want.pop(k, None)
                _state.update(busy=False, left=len(_want))
            return
        with _lock:
            for k in batch:
                if not _needed(*k):
                    _want.pop(k, None)
            _state["left"] = len(_want)


def _do(batch: list[tuple]) -> None:
    with tempfile.TemporaryDirectory(dir=audio.DATA) as td:
        td = Path(td)
        # 1) BS-RoFormer on the record around each segment -> voice and music
        jobs = {}
        for tid, seg, _lead in batch:
            if store.exists(path(tid, "voc", seg)):
                continue
            t0, t1 = seg
            mix = audio.read_stem(tid, "inst", t0, t1 - t0) + audio.read_stem(tid, "vocals", t0, t1 - t0)
            f = td / f"{tid}_{seg[0]:.1f}_{seg[1]:.1f}.wav"
            sf.write(f, mix * HEADROOM, SR, subtype="FLOAT")
            jobs[str(f)] = (tid, seg)
        if jobs:
            res = _run(VOCALS_MODEL, [Path(k) for k in jobs], td)
            for f, outs in res.items():
                tid, seg = jobs[f]
                for o in outs:
                    kind = "voc" if o.endswith("voc.wav") else "inst"
                    x, _ = sf.read(o, dtype="float32", always_2d=True)
                    sf.write(path(tid, kind, seg), x / HEADROOM, SR, subtype="FLOAT")
        # 2) karaoke model on the clean voice -> the main singer only
        jobs = {}
        for tid, seg, lead in batch:
            if not lead or store.exists(path(tid, "lead", seg)) or not store.exists(path(tid, "voc", seg)):
                continue
            x, _ = sf.read(store.fetch(path(tid, "voc", seg)), dtype="float32", always_2d=True)
            f = td / f"L{tid}_{seg[0]:.1f}_{seg[1]:.1f}.wav"
            sf.write(f, x * HEADROOM, SR, subtype="FLOAT")
            jobs[str(f)] = (tid, seg)
        if jobs and (MODELS / LEAD_MODEL).exists():
            res = _run(LEAD_MODEL, [Path(k) for k in jobs], td)
            for f, outs in res.items():
                tid, seg = jobs[f]
                for o in outs:
                    if o.endswith("voc.wav"):
                        x, _ = sf.read(o, dtype="float32", always_2d=True)
                        sf.write(path(tid, "lead", seg), x / HEADROOM, SR, subtype="FLOAT")
        # 3) echo and room out of the voice that will be used
        jobs = {}
        for tid, seg, lead in batch:
            base, out = ("lead", "dlead") if lead else ("voc", "dvoc")
            if store.exists(path(tid, out, seg)) or not store.exists(path(tid, base, seg)):
                continue
            x, _ = sf.read(store.fetch(path(tid, base, seg)), dtype="float32", always_2d=True)
            f = td / f"D{tid}_{base}_{seg[0]:.1f}_{seg[1]:.1f}.wav"
            sf.write(f, x * HEADROOM, SR, subtype="FLOAT")
            jobs[str(f)] = (tid, seg, base, out)
        if jobs and dereverb_available():
            res = _run(DEREVERB_MODEL, [Path(k) for k in jobs], td)
            for f, outs in res.items():
                tid, seg, base, out = jobs[f]
                dry = next((o for o in outs if o.endswith("dry.wav")), None)
                if dry is None:
                    continue
                x, _ = sf.read(store.fetch(path(tid, base, seg)), dtype="float32", always_2d=True)
                d, _ = sf.read(dry, dtype="float32", always_2d=True)
                n = min(len(x), len(d))
                d = d[:n] / HEADROOM
                sf.write(path(tid, out, seg), d + KEEP_ROOM * (x[:n] - d), SR, subtype="FLOAT")
