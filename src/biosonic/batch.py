"""Score every candidate interval in saved parts, so an interrupted run can resume."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from biosonic.classify import top_labels


def load_parts(folder):
    """{candidate_id: score of every class} from the parts saved so far."""
    done = {}
    for path in sorted(Path(folder).glob("part_*.npz")):
        with np.load(path) as part:
            done.update(zip(part["ids"].tolist(), part["scores"]))
    return done


def score_all(table, score_one, folder, stamp, save_every, progress=print):
    """Call score_one(row) for every candidate not yet saved. `stamp` describes the
    model and preprocessing; parts made with different settings are never mixed."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp_file = folder / "stamp.json"
    if not stamp_file.exists():
        stamp_file.write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    elif json.loads(stamp_file.read_text(encoding="utf-8")) != stamp:
        raise SystemExit(f"{folder} was made with different settings; move it away first")
    done = load_parts(folder)
    todo = [r for r in table.itertuples() if r.candidate_id not in done]
    number = len(list(folder.glob("part_*.npz")))
    for first in range(0, len(todo), save_every):
        rows = todo[first:first + save_every]
        scores = np.stack([score_one(r) for r in rows]).astype("float32")
        part = folder / f"part_{number:05d}.npz"
        with open(part.with_suffix(".tmp"), "wb") as f:
            np.savez(f, ids=np.array([r.candidate_id for r in rows]), scores=scores)
        os.replace(part.with_suffix(".tmp"), part)  # never leaves a half-written part
        done.update((r.candidate_id, s) for r, s in zip(rows, scores))
        number += 1
        progress(f"{len(done)} of {len(table)} candidates scored")
    return done


def prediction_rows(table, done, labels, top_k, uncertain_below):
    """One row per candidate with its original top labels and scores."""
    rows = []
    for r in table.itertuples():
        top = top_labels(done[r.candidate_id], labels, top_k)
        row = {"candidate_id": r.candidate_id, "start_seconds": r.start_seconds,
               "end_seconds": r.end_seconds, "peak_seconds": r.peak_seconds, "split": r.split,
               "predicted": top[0][0] if top[0][1] >= uncertain_below else "uncertain"}
        for i, (label, score) in enumerate(top, 1):
            row[f"label_{i}"], row[f"score_{i}"] = label, score
        rows.append(row)
    return pd.DataFrame(rows)
