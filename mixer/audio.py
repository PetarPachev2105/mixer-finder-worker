"""Decoding, stem separation and the on-disk track cache."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("MIXER_DATA") or ROOT / "data")  # worker: scratch space, emptied after every job
TRACKS = DATA / "tracks"
RENDERS = DATA / "renders"
UPLOADS = DATA / "uploads"
for _d in (TRACKS, RENDERS, UPLOADS):
    _d.mkdir(parents=True, exist_ok=True)

_model = None
_model_lock = threading.Lock()
# Demucs is memory- and CPU-hungry; never run two separations at once.
_separate_lock = threading.Lock()


def file_id(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def decode(path: Path, sr: int = SR, start: float | None = None, dur: float | None = None) -> np.ndarray:
    """Decode any audio file to float32 stereo, shape (n, 2)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{max(0.0, start):.6f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.6f}"]
    cmd += ["-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    out = subprocess.run(cmd, capture_output=True, start_new_session=True)
    if out.returncode != 0:
        print("ffmpeg:", out.stderr.decode(errors="replace")[:500])
        raise ValueError("Не мога да прочета този файл като аудио. Провери дали не е повреден.")
    wav = np.frombuffer(out.stdout, dtype=np.float32).reshape(-1, 2).copy()
    if not len(wav):
        raise ValueError("В този файл няма звук.")
    return wav


def _get_model():
    global _model
    with _model_lock:
        if _model is None:
            from demucs.pretrained import get_model

            _model = get_model("htdemucs")
            _model.eval()
        return _model


def device() -> str:
    """cuda (DigitalOcean GPU), mps (Apple M chips) or cpu. DEVICE=cpu forces the processor."""
    import torch

    want = os.environ.get("DEVICE", "auto")
    if want != "auto":
        return want
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def separate(wav: np.ndarray, progress=None) -> dict[str, np.ndarray]:
    """Split a stereo mix into stems. Returns {name: (n, 2) float32}."""
    import torch
    from demucs.apply import apply_model

    model = _get_model()
    x = torch.from_numpy(wav.T.copy())  # (2, n)
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    x = (x - mean) / std
    with _separate_lock, torch.no_grad():
        if progress:
            progress("Разделям вокал и инструментал…")
        out = apply_model(model, x[None], device=device(), shifts=1, split=True, overlap=0.25, progress=False)[0]
    out = out.cpu()
    out = out * std + mean
    return {name: out[i].T.numpy().astype(np.float32) for i, name in enumerate(model.sources)}


def track_dir(tid: str) -> Path:
    return TRACKS / tid


def load_meta(tid: str) -> dict | None:
    from . import store

    p = store.fetch(track_dir(tid) / "meta.json")
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_meta(tid: str, meta: dict) -> None:
    (track_dir(tid) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))


def write_stem(tid: str, name: str, wav: np.ndarray) -> Path:
    p = track_dir(tid) / f"{name}.flac"
    sf.write(p, wav, SR, subtype="PCM_16")
    return p


def stem_path(tid: str, name: str) -> Path:
    from . import store  # downloaded from R2 when it is not on this machine
    return store.fetch(track_dir(tid) / f"{name}.flac")


def read_stem(tid: str, name: str, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    p = stem_path(tid, name)
    with sf.SoundFile(p) as f:
        s = int(max(0.0, start) * f.samplerate)
        s = min(s, len(f))
        f.seek(s)
        n = -1 if dur is None else int(dur * f.samplerate)
        return f.read(n, dtype="float32", always_2d=True)
