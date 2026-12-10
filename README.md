# mixer-finder-worker

The heavy half of the mashup app. It takes jobs from a Postgres queue, does the work and puts the results in
Cloudflare R2. Run as many workers as you like (laptop, MacBook, a GPU droplet): each one claims jobs with
`FOR UPDATE SKIP LOCKED`, so two never take the same job.

| job | what it makes |
|---|---|
| `analyze` | YouTube link / name or an uploaded file -> stems (Demucs), beat grid, key, voice map, waves, words |
| `words` | `words.json` (faster-whisper) |
| `roformer` | the cleaner BS-RoFormer voice `vocals_rf.flac` |
| `clean` | cleaned voice segments for the puzzle (`clean/*.wav`) |
| `reanalyze` | the analysis again from the stems |

The app ([mixer-finder-server](../mixer-finder-server)) only reads what this writes. The contract between them:

- R2 bucket `mixer-finder`, one folder per song: `mixer/tracks/<id>/` with `meta.json`, `puzzle.json`,
  `wave.json`, `words.json`, `venv.npy`, `stems.json`, `vocals.flac`, `inst.flac`, `drums22.flac`, `harm22.flac`,
  optional `vocals_rf.flac` and `clean/*.wav`.
- Postgres tables `mixer_tracks` (one row per song, `rev` bumps on every change), `mixer_jobs` (the queue) and
  `mixer_files` (what R2 holds). Schema in `mixer/db.py`, created on first use.

Nothing stays on the worker but a small cache (`MIXER_CACHE_GB`, default 2).

## Run

```bash
./setup.sh   # once: ffmpeg, Python packages (CUDA / CPU / Apple torch), all models, .env from the example
./run.sh     # the worker, until Ctrl+C   (./run.sh --once: until the queue is empty)
```

Fill `.env` with the R2 keys and the database (`DB_*` from DigitalOcean or `DATABASE_URL`). The same
values go into mixer-finder-server's `.env`. `DEVICE=auto` picks CUDA, then Apple MPS, then the CPU.

## Tools

- `tools/enqueue.py` - queue YouTube links or names (`--file links.txt`), or re-run the held songs (`--held`)
- `tools/library.py` - the list of top Bulgarian and world hits as YouTube links
- `tools/import_old.py` - one time: songs of the old single app into Postgres
