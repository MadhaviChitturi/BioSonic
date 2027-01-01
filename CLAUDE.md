# BioSonic MigrantWatch: project rules

Nocturnal bird flight-call detection (PCEN + CRNN), tentative species prediction (AST) and night activity analysis, using BirdVox-full-night Unit 01. The build follows PROMPT_BOOK.md, one phase at a time.

## Standing rules

- Never run `git commit` or `git push`. The user does that manually.
- Work only on the phase the user asks for, then stop.
- Never invent or estimate a result. Every number in a report must come from a file produced by code. Write "not measured" if it is missing.
- Species outputs are "predicted" or "tentative". Never report species accuracy on BirdVox.
- Detections are "candidate calls", never bird counts or confirmed migration.
- All settings live in `configs/config.yaml`. Training and inference must call the same feature function.
- The PC has about 7 GB RAM and no GPU. Never load the full recording into memory; read it in chunks.
- Fix random seeds. Save the config used beside each result.
- Ask before downloading anything, stating file, source and size.
- Reusable code goes in `src/biosonic/`, runnable steps in `scripts/`, tests in `tests/`.

## Environment

- Run Python as `.venv/Scripts/python.exe` (Python 3.14, CPU only).
- Pinned packages are in `requirements.txt`.

## Data facts

- Read `docs/data_notes.md` before working with the data. It covers the 4-hour start-time error, unreliable annotated frequencies and the PCEN start-up problem.
- Read `docs/dataset.md` before using the clips. Rows of `unit01_X_pcen.npy` and `unit01_y_labels.npy` follow `data/processed/unit01_clips.csv`, which holds the split.
