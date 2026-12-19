"""Runs inside MIXER_SEP/sepvenv (~/.cache/mixer-finder): one model loaded once, many short files.

usage: clean_worker.py <model file> <model dir> <out dir> <wav> [<wav> ...]
Prints one JSON line per file: {"in": path, "out": [paths]}.
"""
import json
import sys
from pathlib import Path

import torch
from audio_separator.separator import Separator

torch.set_num_threads(12)

model, model_dir, out_dir, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sep = Separator(
    log_level=30, model_file_dir=model_dir, output_dir=out_dir, output_format="WAV",
    normalization_threshold=1.0, amplification_threshold=0.0,
    mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 1, "overlap": 2, "pitch_shift": 0},
)
sep.load_model(model_filename=model)
for f in files:
    stem = Path(f).stem
    out = sep.separate(f, custom_output_names={"Vocals": f"{stem}__voc", "Instrumental": f"{stem}__inst",
                                           "No Reverb": f"{stem}__dry", "Reverb": f"{stem}__wet"})
    print(json.dumps({"in": f, "out": [str(Path(out_dir) / Path(o).name) for o in out]}), flush=True)
