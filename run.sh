#!/usr/bin/env bash
# Starts the worker: takes jobs until stopped.  ./run.sh [--once] [--kinds=analyze,words]
# Ctrl+C: stop after the song in hand. Ctrl+C twice: now (the job goes back to the queue). ./stop.sh: stop all here.
cd "$(dirname "$0")" && rm -f .stop && exec .venv/bin/python worker.py "$@"
