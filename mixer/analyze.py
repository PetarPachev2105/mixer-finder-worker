"""Per-track analysis: stems, beat grid, meter, harmony of the instrumental, pitch content of the vocal."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal, stats

from . import audio, store

VERSION = 7
SRA = 22050  # analysis sample rate
HOP = 256  # ~11.6 ms, rhythm features
CHOP = 1024  # chroma hop
VHOP = 512  # vocal pitch hop

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _mono22(x: np.ndarray) -> np.ndarray:
    return librosa.resample(x.mean(axis=1), orig_sr=audio.SR, target_sr=SRA, res_type="soxr_hq")


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def _r(a, nd=4):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


# ---------------------------------------------------------------- rhythm

def fit_grid(times: np.ndarray) -> tuple[float, float]:
    """Robust straight-line fit of beat times -> (period, intercept)."""
    idx = np.arange(len(times))
    if len(times) < 4:
        return float(np.median(np.diff(times))) if len(times) > 1 else 0.5, float(times[0]) if len(times) else 0.0
    slope, intercept, _, _ = stats.theilslopes(times, idx)
    return float(slope), float(intercept)


def _acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    ac = ac / (n - np.arange(max_lag + 1))  # unbiased
    return ac / (ac[0] + 1e-12)


def band_onsets(y: np.ndarray) -> np.ndarray:
    """Onset strength in a few frequency bands (kick/bass, low-mid, mid, highs): shape (bands, frames)."""
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SRA, hop_length=HOP, n_mels=48, fmax=8000), ref=np.max)
    return librosa.onset.onset_strength_multi(S=S, sr=SRA, hop_length=HOP, channels=[0, 4, 12, 24, 48])


def rhythm_acf(y: np.ndarray, max_sec: float = 16.0) -> np.ndarray:
    """How strongly the rhythm repeats at each lag (in HOP frames).

    Hi-hats tick on every subdivision and repeat at any lag, so the bands are autocorrelated
    separately and the highs count least: only at real metric levels do the kick and snare
    patterns line up with themselves.
    """
    bands = band_onsets(y)
    max_lag = int(min(bands.shape[1] - 2, max_sec * SRA / HOP))
    weights = np.array([1.0, 1.0, 0.8, 0.3])
    return sum(w * _acf(b, max_lag) for w, b in zip(weights, bands)) / weights.sum()


def _acf_at(ac: np.ndarray, sec: float, tol: float = 0.02) -> tuple[float, float]:
    """Peak value near a lag, and the lag (sec) where it sits."""
    fps = SRA / HOP
    c = sec * fps
    w = max(1, int(round(c * tol)))
    lo, hi = int(round(c)) - w, int(round(c)) + w + 1
    if lo < 1 or hi > len(ac):
        return 0.0, sec
    i = lo + int(np.argmax(ac[lo:hi]))
    return float(ac[i]), i / fps


FAMILIES = {
    "4/4": (4, 8, 16),
    "3/4": (6, 12),
    "5/8": (5, 10),
    "7/8": (7, 14),
    "9/8": (9, 18),
    "11/8": (11,),
}


def estimate_rhythm(ac: np.ndarray) -> tuple[float, int, dict]:
    """Beat period (sec), beats per bar and a meter guess.

    Works from the bar down instead of from the beat up: find the strongest long repetition
    (a bar, or two), then ask into how many equal steps it divides so that the rhythm also
    repeats at those steps. 8 steps -> 4/4, 7 -> 7/8, 9 -> 9/8 and so on. Starting from the
    bar is what keeps the dotted pulse of a 3+3+2 kick from being mistaken for the beat.

    Heuristic. Good at telling a steady 4/4 from "something else"; the exact odd-meter label is a guess.
    """
    fps = SRA / HOP
    lo, hi = int(0.9 * fps), min(len(ac) - 1, int(4.5 * fps))
    peaks, _ = signal.find_peaks(ac[lo:hi])
    peaks = peaks + lo if len(peaks) else np.array([lo + int(np.argmax(ac[lo:hi]))])
    top = ac[peaks].max()
    P = int(peaks[ac[peaks] >= 0.9 * top][0]) / fps  # shortest of the near-equal repetitions
    v2, p2 = _acf_at(ac, 2 * P, 0.01)  # sharpen using the next repetition
    if v2 > 0.3:
        P = p2 / 2

    support = {}
    for n in sorted({n for f in FAMILIES.values() for n in f}):
        vals = [_acf_at(ac, k * P / n, 0.012)[0] for k in range(1, n) if k * P / n >= 0.12]
        support[n] = float(np.mean(vals)) if vals else 0.0
    fam = {name: max(support[n] for n in ns) for name, ns in FAMILIES.items()}
    order = sorted(fam, key=fam.get, reverse=True)
    best, second = order[0], order[1]
    conf = (fam[best] - fam[second]) / (abs(fam[best]) + 1e-9)
    n_best = max(FAMILIES[best], key=lambda n: support[n])

    def nearest_100(cands):
        return min(cands, key=lambda t: abs(np.log2(60.0 / t / 100.0)))

    if best == "4/4":
        period, bpb = nearest_100([P / m for m in (1, 2, 4, 8, 16)]), 4
    elif best == "3/4":
        period, bpb = nearest_100([P / m for m in (3, 6, 12)]), 3
    else:
        period, bpb = P / n_best, FAMILIES[best][0]  # count the short pulse; beats are uneven anyway
    meter = {
        "label": best,
        "confidence": round(float(np.clip(conf, 0, 1)), 3),
        "strength": round(fam[best], 3),
        "bar": round(P, 4),
        "scores": {k: round(v, 3) for k, v in fam.items()},
    }
    return float(period), bpb, meter


def beat_average(values: np.ndarray, frame_times: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    """Mean of a framewise feature inside each beat interval. values: (frames,) or (frames, k)."""
    edges = np.searchsorted(frame_times, np.append(beat_times, beat_times[-1] + (beat_times[-1] - beat_times[-2])))
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = values[a:max(b, a + 1)]
        out.append(seg.mean(axis=0) if len(seg) else np.zeros(values.shape[1:]))
    return np.array(out)


def groove_profile(oenv: np.ndarray, beat_times: np.ndarray, phase: int, span: int = 2, bins: int = 24) -> np.ndarray:
    """Where inside a 2-beat cell the onsets fall. Captures straight vs swung/triplet feel."""
    t = np.arange(len(oenv)) * HOP / SRA
    pos = np.interp(t, beat_times, np.arange(len(beat_times)), left=np.nan, right=np.nan)
    ok = ~np.isnan(pos)
    ph = ((pos[ok] - phase) % span) / span
    idx = np.minimum((ph * bins).astype(int), bins - 1)
    prof = np.bincount(idx, weights=oenv[ok], minlength=bins).astype(float)
    return prof / (prof.sum() + 1e-9)


def downbeat_phase(low_b: np.ndarray, chroma_b: np.ndarray, bpb: int) -> tuple[int, float]:
    """Which beat of the bar the grid starts on, from chord changes and low-end hits."""
    n = len(low_b)
    a, b = chroma_b[:-1], chroma_b[1:]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    flux = np.concatenate([[0.0], 1.0 - cos])

    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)

    feat = z(flux) + 0.6 * z(low_b)
    sc = np.array([feat[p:n:bpb].mean() for p in range(bpb)])
    order = np.argsort(sc)[::-1]
    conf = float(sc[order[0]] - sc[order[1]])
    return int(order[0]), conf


# ---------------------------------------------------------------- harmony

def key_label(profile: np.ndarray) -> dict:
    best = (-2.0, "")
    p = np.asarray(profile, dtype=float)
    for i in range(12):
        for tmpl, name in ((KS_MAJOR, "мажор"), (KS_MINOR, "минор")):
            r = float(np.corrcoef(p, np.roll(tmpl, i))[0, 1])
            if r > best[0]:
                best = (r, f"{NOTES[i]} {name}")
    return {"label": best[1], "confidence": round(best[0], 3)}


def vocal_pitch(yv: np.ndarray) -> dict:
    f0, voiced, vprob = librosa.pyin(
        yv, fmin=70.0, fmax=900.0, sr=SRA, frame_length=2048, hop_length=VHOP, fill_na=np.nan
    )
    rms = librosa.feature.rms(y=yv, frame_length=2048, hop_length=VHOP)[0][: len(f0)]
    midi = librosa.hz_to_midi(f0)
    d = np.abs(np.diff(midi, prepend=midi[:1]))
    d2 = np.abs(np.diff(midi, append=midi[-1:]))
    floor = 0.05 * np.percentile(rms, 98)
    stable = voiced & (d < 0.5) & (d2 < 0.5) & (rms > floor)
    w = np.where(stable, np.nan_to_num(vprob) * rms, 0.0)
    active = voiced & (rms > floor)
    if w.sum() <= 0:
        return {"ok": False, "active": active, "w": w, "pcs": np.zeros(len(f0), int), "tuning": 0.0, "profile": np.zeros(12)}
    m = np.nan_to_num(midi)
    ang = np.angle(np.sum(w * np.exp(2j * np.pi * m)))
    tuning = float(ang / (2 * np.pi))  # semitones the voice sits above the A440 grid
    pcs = np.mod(np.round(m - tuning).astype(int), 12)
    profile = np.bincount(pcs, weights=w, minlength=12).astype(float)
    profile /= profile.sum()
    mm = m[stable]
    return {
        "ok": True,
        "active": active,
        "w": w,
        "pcs": pcs,
        "tuning": tuning,
        "profile": profile,
        "median_midi": float(np.median(mm)),
        "low_midi": float(np.percentile(mm, 5)),
        "high_midi": float(np.percentile(mm, 95)),
    }


# ---------------------------------------------------------------- pipeline

STEMS_VERSION = 1


def ensure_stems(path: Path, tid: str, name: str, progress) -> None:
    """Separate once and keep the stems on disk, so the analysis can be redone without it.

    vocals.flac / inst.flac are full quality (used for rendering); drums22 / harm22 are small
    mono copies used only for analysis.
    """
    d = audio.track_dir(tid)
    marker = store.fetch(d / "stems.json")
    if marker.exists() and json.loads(marker.read_text()).get("version") == STEMS_VERSION:
        return
    progress("Чета файла…")
    wav = audio.decode(path)
    duration = len(wav) / audio.SR
    if duration < 20:
        raise ValueError("Файлът е твърде къс (под 20 секунди).")
    if duration > 15 * 60:
        raise ValueError("Файлът е твърде дълъг (над 15 минути).")
    stems = audio.separate(wav, progress)
    audio.write_stem(tid, "vocals", stems["vocals"])
    audio.write_stem(tid, "inst", stems["drums"] + stems["bass"] + stems["other"])
    sf.write(d / "drums22.flac", _mono22(stems["drums"]), SRA, subtype="PCM_16")
    sf.write(d / "harm22.flac", _mono22(stems["bass"] + stems["other"]), SRA, subtype="PCM_16")
    marker.write_text(json.dumps({"version": STEMS_VERSION, "duration": duration, "name": name}, ensure_ascii=False))


def analyze_file(path: Path, name: str, progress=lambda m: None) -> dict:
    tid = audio.file_id(path)
    meta = audio.load_meta(tid)
    if meta and meta.get("version") == VERSION:
        return meta
    d = audio.track_dir(tid)
    fresh = not d.exists()
    d.mkdir(parents=True, exist_ok=True)
    try:
        ensure_stems(path, tid, name, progress)
        return analyze_stems(tid, name, progress)
    except Exception:
        if fresh:
            shutil.rmtree(d, ignore_errors=True)
        raise


def reanalyze(tid: str, progress=lambda m: None) -> dict:
    """Redo the analysis of an already separated track (after the analysis code changed)."""
    info = json.loads(store.read_text(audio.track_dir(tid) / "stems.json"))
    return analyze_stems(tid, info.get("name", tid), progress)


def analyze_stems(tid: str, name: str, progress) -> dict:
    d = audio.track_dir(tid)
    duration = json.loads(store.read_text(d / "stems.json"))["duration"]
    progress("Търся темпото и размера…")
    y_dr, _ = sf.read(store.fetch(d / "drums22.flac"), dtype="float32")
    y_hm, _ = sf.read(store.fetch(d / "harm22.flac"), dtype="float32")
    y_vo = _mono22(audio.read_stem(tid, "vocals"))
    n = min(len(y_dr), len(y_hm), len(y_vo))
    y_dr, y_hm, y_vo = y_dr[:n], y_hm[:n], y_vo[:n]
    y_mix = y_dr + y_hm + y_vo

    def nz(x):
        return x / (np.percentile(x, 99) + 1e-9)

    oenv_d = librosa.onset.onset_strength(y=y_dr, sr=SRA, hop_length=HOP)
    oenv_h = librosa.onset.onset_strength(y=y_hm, sr=SRA, hop_length=HOP)
    drum_ratio = _rms(y_dr) / (_rms(y_dr + y_hm) + 1e-9)
    wd = 0.75 if drum_ratio > 0.15 else 0.3
    oenv = wd * nz(oenv_d) + (1 - wd) * nz(oenv_h)

    ac = rhythm_acf(y_dr + y_hm)
    guess, bpb, meter = estimate_rhythm(ac)
    _, beat_frames = librosa.beat.beat_track(
        onset_envelope=oenv, sr=SRA, hop_length=HOP, bpm=60.0 / guess, tightness=100, trim=False
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=SRA, hop_length=HOP)
    if len(beat_times) < 16:
        raise ValueError("Не намерих стабилен ритъм в този файл.")
    period, _ = fit_grid(beat_times)
    bpm = 60.0 / period
    steady = float(np.std(np.diff(beat_times)) / period)

    # low-end envelope (kick + bass) per beat
    sos = signal.butter(4, 150, btype="low", fs=SRA, output="sos")
    low = signal.sosfilt(sos, y_dr + y_hm)
    low_env = librosa.feature.rms(y=low, frame_length=1024, hop_length=HOP)[0]
    t_env = np.arange(len(low_env)) * HOP / SRA
    low_b = beat_average(low_env, t_env, beat_times)
    drum_env = librosa.feature.rms(y=y_dr, frame_length=1024, hop_length=HOP)[0]
    drum_b = beat_average(drum_env, t_env, beat_times)
    inst_env = librosa.feature.rms(y=y_dr + y_hm, frame_length=1024, hop_length=HOP)[0]
    inst_b = beat_average(inst_env, t_env, beat_times)

    progress("Анализирам хармонията…")
    tuning_i = float(librosa.estimate_tuning(y=y_hm, sr=SRA))
    chroma = librosa.feature.chroma_cqt(y=y_hm, sr=SRA, hop_length=CHOP, tuning=tuning_i, bins_per_octave=36).T
    c_rms = librosa.feature.rms(y=y_hm, frame_length=2048, hop_length=CHOP)[0]
    n = min(len(chroma), len(c_rms))
    chroma, c_rms = chroma[:n], c_rms[:n]
    inst_profile = (chroma * c_rms[:, None]).sum(0)
    inst_profile = inst_profile / (inst_profile.sum() + 1e-9)
    t_ch = np.arange(n) * CHOP / SRA
    chroma_b = beat_average(chroma * c_rms[:, None], t_ch, beat_times)
    phase, phase_conf = downbeat_phase(low_b, chroma_b, bpb)

    progress("Следя мелодията на вокала…")
    vp = vocal_pitch(y_vo)
    t_v = np.arange(len(vp["w"])) * VHOP / SRA
    onehot = np.zeros((len(vp["w"]), 12))
    onehot[np.arange(len(vp["w"])), vp["pcs"]] = vp["w"]
    voc_pc_b = beat_average(onehot, t_v, beat_times)
    voc_act_b = beat_average(vp["active"].astype(float), t_v, beat_times)
    voc_level = _rms(y_vo) / (_rms(y_mix) + 1e-9)
    active_frac = float(vp["active"].mean())
    has_vocal = bool(vp["ok"] and active_frac > 0.06 and voc_level > 0.08)
    oenv_v = librosa.onset.onset_strength(y=y_vo, sr=SRA, hop_length=HOP)

    cmax = chroma_b.max() + 1e-9
    vmax = voc_pc_b.max() + 1e-9
    meta = {
        "id": tid,
        "version": VERSION,
        "name": name,
        "duration": round(duration, 2),
        "bpm": round(bpm, 2),
        "period": round(period, 5),
        "beats": _r(beat_times, 4),
        "meter": meter,
        "bpb": bpb,
        "steady": round(steady, 4),
        "phase": phase,
        "phase_confidence": round(phase_conf, 3),
        "drum_ratio": round(drum_ratio, 3),
        "tuning": round(tuning_i, 3),
        "inst_profile": _r(inst_profile),
        "key": key_label(inst_profile),
        "groove_inst": _r(groove_profile(oenv_d if drum_ratio > 0.15 else oenv, beat_times, phase), 5),
        "groove_voc": _r(groove_profile(oenv_v, beat_times, phase), 5),
        "vocal": {
            "present": has_vocal,
            "level": round(voc_level, 3),
            "active": round(active_frac, 3),
            "tuning": round(vp["tuning"], 3),
            "profile": _r(vp["profile"]),
            "key": key_label(vp["profile"]) if vp["ok"] else None,
            "median_midi": round(vp.get("median_midi", 0.0), 2),
            "low_midi": round(vp.get("low_midi", 0.0), 2),
            "high_midi": round(vp.get("high_midi", 0.0), 2),
        },
        "beat": {
            "chroma": _r(chroma_b / cmax, 3),
            "voc_pc": _r(voc_pc_b / vmax, 3),
            "voc_act": _r(voc_act_b, 3),
            "drums": _r(drum_b / (drum_b.max() + 1e-9), 3),
            "inst": _r(inst_b / (inst_b.max() + 1e-9), 3),
        },
    }
    audio.save_meta(tid, meta)
    return meta
