#!/usr/bin/env bash
# Every worker started from this folder finishes the song in hand and stops. ./run.sh starts again.
cd "$(dirname "$0")" && touch .stop && echo "The workers stop after their current song."
