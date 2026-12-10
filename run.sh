#!/usr/bin/env bash
# Starts the worker: takes jobs until stopped (Ctrl+C).  ./run.sh [--once] [--kinds=analyze,words]
cd "$(dirname "$0")" && exec .venv/bin/python worker.py "$@"
