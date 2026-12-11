#!/usr/bin/env bash
# One time on a new machine: system tools, Python packages and every model.  ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

need() { command -v "$1" >/dev/null 2>&1; }
if ! need ffmpeg; then
  if [[ "$(uname)" == "Darwin" ]]; then
    need brew || { echo "Install Homebrew first: https://brew.sh"; exit 1; }
    brew install ffmpeg
  else
    sudo apt-get update && sudo apt-get install -y ffmpeg
  fi
fi

# Python 3.10 or newer: on 3.9 (the Mac's built-in one) pip gets an old audio-separator without the RoFormer models
new_enough() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; }
PY=""
for p in python3.12 python3.11 python3.13 python3.10 python3; do need "$p" && new_enough "$p" && { PY="$p"; break; }; done
if [[ -z "$PY" ]]; then
  if [[ "$(uname)" == "Darwin" ]]; then brew install python@3.12 && PY="$(brew --prefix)/bin/python3.12"
  else sudo apt-get install -y python3 python3-venv && PY=python3; fi
fi
new_enough "$PY" || { echo "Need Python 3.10 or newer, found $("$PY" -V)"; exit 1; }
if [[ -d .venv ]] && ! new_enough .venv/bin/python; then
  echo "Old .venv on $(.venv/bin/python -V), making it again with $("$PY" -V)"
  rm -rf .venv
fi
[[ -d .venv ]] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip

# torch: CUDA build on NVIDIA, CPU build on Linux without a GPU, the normal one (with Apple MPS) on a Mac
if [[ "$(uname)" != "Darwin" ]]; then
  if need nvidia-smi; then .venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
  else .venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu; fi
fi
echo "Python packages (torch is big: several minutes)…"
.venv/bin/pip install -r requirements.txt

[[ -f .env ]] || { cp .env.example .env; echo "Made .env: fill in the R2 keys and the database (DB_* or DATABASE_URL)."; }
.venv/bin/python tools/models.py
.venv/bin/python -c "from mixer import audio; print('device:', audio.device())"
echo "Ready. Start the worker with ./run.sh"
