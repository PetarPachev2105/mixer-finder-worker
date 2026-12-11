"""Per-song data for the puzzle: bar grid, voice level per 1/8 bar, sung lines, words, waves, RoFormer voice.

Made once per song by the worker; mixer-finder-server only reads the files (puzzle.json, venv.npy, words.json, wave.json).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from . import audio, store

PVER = 2  # bump when the per-track puzzle data changes
SR = audio.SR
EHOP = 256  # envelope hop, ~5.8 ms

LOUD, SOFT = -12.0, -20.0  # dB under the singer's loud level: "sings", "sings quietly"


# ---------------------------------------------------------------- per-track data

def bar_times(meta: dict) -> np.ndarray:
    """Bar line times from the beat grid, extended with the bar length to cover the whole song."""
    bt = np.asarray(meta["beats"], dtype=float)
    bars = list(bt[meta["phase"]::meta["bpb"]])
    P = meta["period"] * meta["bpb"]
    while bars[0] > 0.02:
        bars.insert(0, bars[0] - P)
    while bars[-1] < meta["duration"]:
        bars.append(bars[-1] + P)
    return np.round(np.array(bars), 4)


def bar_at(bars: np.ndarray, t: float) -> float:
    """Fractional bar position of a time."""
    i = int(np.clip(np.searchsorted(bars, t, side="right") - 1, 0, len(bars) - 2))
    return i + (t - bars[i]) / (bars[i + 1] - bars[i])


def time_at(bars: np.ndarray, b: float) -> float:
    i = int(np.clip(np.floor(b), 0, len(bars) - 2))
    return float(bars[i] + (b - i) * (bars[i + 1] - bars[i]))


def vocal_path(tid: str) -> Path:
    """The cleaner RoFormer voice when it was made, otherwise the demucs one."""
    rf = audio.track_dir(tid) / "vocals_rf.flac"
    return store.fetch(rf) if store.exists(rf) else audio.stem_path(tid, "vocals")


def _env_db(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=1) if x.ndim > 1 else x
    n = len(m) // EHOP
    fr = np.sqrt(np.mean(m[: n * EHOP].reshape(n, EHOP) ** 2, axis=1) + 1e-12)
    fr = signal.sosfiltfilt(signal.butter(1, 12, fs=SR / EHOP, output="sos"), fr)  # ~13 ms smoothing
    return (20 * np.log10(np.maximum(fr, 1e-7))).astype(np.float32)


def _envelope(tid: str) -> tuple[np.ndarray, float]:
    """Voice envelope (dB per EHOP) and the singer's loud level."""
    d = audio.track_dir(tid)
    p = d / "venv.npy"
    src = vocal_path(tid)
    if p.exists() and p.stat().st_mtime >= src.stat().st_mtime:
        e = np.load(p)
    else:
        x, _ = sf.read(src, dtype="float32", always_2d=True)
        e = _env_db(x)
        np.save(p, e)
    act = e[e > e.max() - 45]
    ref = float(np.percentile(act, 95)) if len(act) else float(e.max())
    return e, ref


def _phrases(levels: np.ndarray, bars: np.ndarray) -> list[dict]:
    """Runs of sung eighths; gaps shorter than half a bar do not split a line."""
    on = (levels >= SOFT).astype(int)
    runs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < 2:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    # long runs (bleed and reverb fill the breaths) are cut at their quietest eighth into lines of at most 4 bars
    lines, todo = [], merged[::-1]
    while todo:
        a, b = todo.pop()
        if b - a <= 32:
            lines.append((a, b))
            continue
        seg = levels[a + 8:b - 8].astype(float).copy()
        seg -= 3.0 * (((np.arange(a + 8, b - 8)) % 8) == 0)  # prefer a bar line
        k = a + 8 + int(np.argmin(seg))
        todo += [(k + 1, b), (a, k)]
    out = []
    for a, b in lines:
        if b - a < 2:
            continue
        out.append({"e0": a, "e1": b, "t0": round(time_at(bars, a / 8), 3), "t1": round(time_at(bars, b / 8), 3)})
    return out


def prep(tid: str) -> dict:
    """Bar grid, voice level per 1/8 bar and sung lines of one track (cached)."""
    d = audio.track_dir(tid)
    p = d / "puzzle.json"
    meta = audio.load_meta(tid)
    src = vocal_path(tid)
    if p.exists() and p.stat().st_mtime >= src.stat().st_mtime:
        data = json.loads(p.read_text())
        if data.get("pver") == PVER and data.get("mver") == meta["version"]:
            return data
    bars = bar_times(meta)
    e, ref = _envelope(tid)
    fps = SR / EHOP
    levels = []
    for k in range((len(bars) - 1) * 8):
        t0, t1 = time_at(bars, k / 8), time_at(bars, (k + 1) / 8)
        i0, i1 = max(0, int(t0 * fps)), min(len(e), int(t1 * fps))
        if i1 <= i0:
            levels.append(-60.0)
            continue
        lin = np.mean(10 ** (e[i0:i1] / 10))  # energy mean of the eighth
        levels.append(10 * np.log10(lin + 1e-14) - ref)
    levels = np.clip(np.round(np.array(levels)), -60, 6)
    data = {
        "pver": PVER, "mver": meta["version"], "id": tid, "name": meta["name"],
        "duration": meta["duration"], "bpm": meta["bpm"], "key": meta["key"]["label"],
        "bars": bars.tolist(), "levels": levels.astype(int).tolist(), "phrases": _phrases(levels, bars),
        "roformer": src.name == "vocals_rf.flac",
    }
    p.write_text(json.dumps(data, ensure_ascii=False))
    return data


# ---------------------------------------------------------------- words (faster-whisper)

_whisper = None
_whisper_lock = threading.Lock()


def words_path(tid: str) -> Path:
    return audio.track_dir(tid) / "words.json"


def words(tid: str) -> list | None:
    p = words_path(tid)
    return json.loads(p.read_text()) if p.exists() else None


SLAVIC = {"bg", "ru", "mk", "uk", "sr", "hr", "bs", "sl", "be"}  # chalga is often heard as one of these


def language(y) -> str:
    """The language of a voice stem, from its loudest 30 s. Bulgarian and its neighbours count as Bulgarian."""
    sr, win = 16000, 30 * 16000
    if len(y) > win:
        e = (y[: len(y) // sr * sr].astype(np.float64) ** 2).reshape(-1, sr).sum(1)  # energy per second
        i = int(np.argmax(np.convolve(e, np.ones(30), "valid"))) * sr
        y = y[i:i + win]
    lang, prob, _ = _whisper.detect_language(y)
    return "bg" if lang in SLAVIC or prob < 0.5 else lang


def transcribe(tid: str) -> list:
    """Words with times from the voice stem. Whisper skips repeated hooks, so this is only a label."""
    global _whisper
    if (w := words(tid)) is not None:
        return w
    with _whisper_lock:
        if _whisper is None:
            from faster_whisper import WhisperModel

            gpu = audio.device() == "cuda"
            _whisper = WhisperModel(os.environ.get("WHISPER_MODEL", "small"), device="cuda" if gpu else "cpu",
                                    compute_type="float16" if gpu else "int8", cpu_threads=os.cpu_count() or 4)
        y = audio.decode(vocal_path(tid), sr=16000).mean(axis=1)
        segs, _ = _whisper.transcribe(y, language=language(y), word_timestamps=True, beam_size=5,
                                      condition_on_previous_text=False, vad_filter=False)
        out = []
        for s in segs:
            for w in s.words or []:
                out.append([round(w.start, 2), round(w.end, 2), w.word.strip()])
    words_path(tid).write_text(json.dumps(out, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- RoFormer (optional cleaner voice)

def roformer_available() -> bool:
    return (store_models() / "model_bs_roformer_ep_317_sdr_12.9755.ckpt").exists()


def store_models() -> Path:
    from .clean import MODELS
    return MODELS


def run_roformer(tid: str, progress=lambda m: None) -> None:
    """BS-RoFormer voice of a track (about an hour per 5 minutes on this CPU). Writes vocals_rf.flac."""
    d = audio.track_dir(tid)
    with tempfile.TemporaryDirectory(dir=audio.DATA) as td:
        src = Path(td) / "mix.wav"
        inst, _ = sf.read(audio.stem_path(tid, "inst"), dtype="float32", always_2d=True)
        voc, _ = sf.read(audio.stem_path(tid, "vocals"), dtype="float32", always_2d=True)
        n = min(len(inst), len(voc))
        sf.write(src, inst[:n] + voc[:n], SR, subtype="PCM_16")
        del inst, voc
        progress("RoFormer чисти гласа (около час)…")
        from .clean import BIN
        r = subprocess.run([str(BIN), "-c", "from audio_separator.utils.cli import main; main()", str(src),
                            "-m", "model_bs_roformer_ep_317_sdr_12.9755.ckpt", "--model_file_dir", str(store_models()),
                            "--mdxc_overlap", "2", "--output_dir", td, "--output_format", "FLAC"],
                           capture_output=True, text=True, start_new_session=True)
        if r.returncode != 0:  # the separator's own message, not just "exit status 1"
            raise RuntimeError("RoFormer: " + (r.stderr or r.stdout)[-600:])
        got = [p for p in Path(td).glob("*.flac") if "ocal" in p.name and "nstrum" not in p.name]
        if not got:
            raise RuntimeError("RoFormer не върна глас.")
        got[0].replace(d / "vocals_rf.flac")


# ---------------------------------------------------------------- waveforms for the page

WAVE_RATE = 50  # peaks per second
WVER = 1


def waves(tid: str) -> dict:
    """Peak waveforms of the music and the voice, and the bars where the music comes in or explodes."""
    d = audio.track_dir(tid)
    p = d / "wave.json"
    if p.exists():
        w = json.loads(p.read_text())
        if w.get("v") == WVER:
            return w
    meta = audio.load_meta(tid)
    out = {"v": WVER, "rate": WAVE_RATE}
    hop = SR // WAVE_RATE
    for stem in ("inst", "vocals"):
        x, _ = sf.read(audio.stem_path(tid, stem), dtype="float32", always_2d=True)
        m = np.abs(x).max(axis=1)
        n = len(m) // hop
        pk = m[: n * hop].reshape(n, hop).max(axis=1)
        out[stem] = np.round(pk / (pk.max() + 1e-9), 2).tolist()
        if stem == "inst":
            rms = np.sqrt(np.mean(x[: n * hop].mean(axis=1).reshape(n, hop) ** 2, axis=1))
    # music energy per bar -> where it comes in and where it explodes
    bars = bar_times(meta)
    db = []
    for a, b in zip(bars[:-1], bars[1:]):
        i, j = max(0, int(a * WAVE_RATE)), min(len(rms), int(b * WAVE_RATE))
        db.append(10 * np.log10(np.mean(rms[i:j] ** 2) + 1e-12) if j > i else -120.0)
    db = np.array(db)
    top = np.percentile(db[db > -100], 95) if np.any(db > -100) else 0
    rel = db - top
    hits = []
    for k in range(1, len(rel)):
        before = rel[max(0, k - 2):k].mean()
        if rel[k] > -9 and before < -22:
            hits.append({"bar": k, "t": round(float(bars[k]), 2), "kind": "in"})
        elif rel[k] > -6 and rel[k] - before >= 3.0:
            hits.append({"bar": k, "t": round(float(bars[k]), 2), "kind": "up"})
    # drop hits that come right after another
    clean_hits = []
    for h in hits:
        if not clean_hits or h["bar"] - clean_hits[-1]["bar"] > 2:
            clean_hits.append(h)
    out["hits"] = clean_hits
    out["bar_db"] = np.round(np.clip(rel, -40, 0), 1).tolist()
    p.write_text(json.dumps(out))
    return out
