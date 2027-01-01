"""Bridge to the Nighthawk flight-call classifier in its separate Python environment."""

import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import soundfile as sf

from biosonic.data import ROOT, resolve_path

LEVELS = ("species", "group", "family", "order")  # most specific first


def cut_clip(path, start, end, margin):
    """(samples, sample rate, clip start) for one candidate plus a margin, kept inside
    the recording."""
    with sf.SoundFile(str(path)) as f:
        first = max(0, round((start - margin) * f.samplerate))
        last = min(f.frames, round((end + margin) * f.samplerate))
        f.seek(first)
        return f.read(last - first, dtype="float32"), f.samplerate, first / f.samplerate


def run_nighthawk(clips, settings):
    """Run Nighthawk on {id: (samples, sample rate)} and return its raw result."""
    with tempfile.TemporaryDirectory() as folder:
        folder, listed = Path(folder), []
        for number, (name, (samples, sr)) in enumerate(clips.items()):
            sf.write(folder / f"{number}.wav", samples, sr, subtype="FLOAT")
            listed.append({"id": name, "path": str(folder / f"{number}.wav")})
        job = {k: settings[k] for k in ("version", "hop_percent", "threshold_percent", "ap_mask")}
        (folder / "job.json").write_text(json.dumps({**job, "clips": listed}), encoding="utf-8")
        done = subprocess.run(
            [str(resolve_path(settings["python"])), str(ROOT / "scripts" / "nighthawk_runner.py"),
             str(folder / "job.json"), str(folder / "result.json")], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"Nighthawk failed:\n{done.stderr[-3000:]}")
        return json.loads((folder / "result.json").read_text(encoding="utf-8"))


def choose_prediction(detections, peak):
    """Most specific Nighthawk decision that covers the candidate's peak (seconds in the
    clip); the highest score wins within a level. Returns (level, label, score)."""
    found = []
    for d in detections:
        if d["start_sec"] <= peak <= d["end_sec"]:
            for depth, level in enumerate(LEVELS):
                if d.get(level) is not None:
                    found.append((depth, -d[f"prob_{level}"], level, d[level]))
                    break
    if not found:
        return "none", "uncertain", None
    _, score, level, label = min(found)
    return level, label, -score


def prediction_table(raw, peaks):
    """One row per clip: the decision, and the best score at each level."""
    rows = []
    for result in raw["results"]:
        level, label, score = choose_prediction(result["detections"], peaks[result["id"]])
        row = {"id": result["id"], "level": level, "label": label, "score": score}
        for name in LEVELS:
            row[f"best_{name}"], row[f"best_{name}_score"] = result["scores"][name][0]
        rows.append(row)
    return pd.DataFrame(rows)
