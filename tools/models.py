"""Download every model the worker uses, so the first job does not wait for them.

Demucs htdemucs (stems), faster-whisper (words), and for voice cleaning the audio-separator models
BS-RoFormer (voice), Mel-RoFormer karaoke (main singer) and UVR-DeEcho-DeReverb (echo), into MIXER_SEP/models.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mixer import env  # noqa: E402

env.load()


def main() -> None:
    print("demucs htdemucs…", flush=True)
    from demucs.pretrained import get_model

    get_model("htdemucs")
    name = os.environ.get("WHISPER_MODEL", "small")
    print(f"faster-whisper {name}…", flush=True)
    from faster_whisper import WhisperModel

    WhisperModel(name, device="cpu", compute_type="int8")
    try:
        from audio_separator.separator import Separator
    except ImportError as e:  # it is in requirements.txt: a missing piece here makes every clean / roformer job fail
        sys.exit(f"audio-separator does not load: {e}")
    from mixer.clean import DEREVERB_MODEL, LEAD_MODEL, MODELS, VOCALS_MODEL

    MODELS.mkdir(parents=True, exist_ok=True)
    for m in (VOCALS_MODEL, LEAD_MODEL, DEREVERB_MODEL):
        if (MODELS / m).exists():
            print(m, "already here")
            continue
        print(m, "…", flush=True)
        Separator(model_file_dir=str(MODELS), output_dir=str(MODELS), log_level=30).load_model(model_filename=m)
    print("all models ready")


if __name__ == "__main__":
    main()
