"""Run the detector over the whole recording, merge candidates and score them.

Window probabilities are saved and reused, so changing the threshold or merging
does not run the model again. Use --trial-minutes 5 first to estimate the run time.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_annotations, load_config, resolve_path
from biosonic.detect import (count_windows, event_metrics, iter_window_features, match_events,
                             merge_windows, window_table)


def run_model(audio, total, checkpoint, config):
    """Call probability of the first `total` windows."""
    # Imported here so the feature processes do not load PyTorch as well.
    import torch
    from biosonic.model import load_checkpoint, predict_probabilities

    torch.use_deterministic_algorithms(True)
    model, saved = load_checkpoint(checkpoint)
    for section in ("audio", "features"):
        if saved["config"][section] != config[section]:
            raise SystemExit(f"Config section '{section}' changed since training")
    probabilities = np.full(total, np.nan)
    began = time.perf_counter()
    for number, (first, features) in enumerate(iter_window_features(audio, total, config), 1):
        probabilities[first:first + len(features)] = predict_probabilities(model, features)
        if number % 25 == 0:
            print(f"{first + len(features)} of {total} windows, "
                  f"{(time.perf_counter() - began) / 60:.1f} min", flush=True)
    if not np.isfinite(probabilities).all():
        raise SystemExit("Some windows have no probability")
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-minutes", type=float, help="time a short run; saves no detections")
    parser.add_argument("--force", action="store_true", help="run the model even if results exist")
    args = parser.parse_args()
    config = load_config()
    paths, settings = config["paths"], config["inference"]
    audio = resolve_path(paths["audio"])
    checkpoint = resolve_path(paths["models_dir"]) / "crnn_birdvox_unit01.pth"
    outputs = resolve_path(paths["outputs_dir"])
    out = outputs / "detection"
    info = sf.info(str(audio))
    total = count_windows(info.frames, config)

    if args.trial_minutes:
        part = count_windows(round(args.trial_minutes * 60 * info.samplerate), config)
        began = time.perf_counter()
        run_model(audio, part, checkpoint, config)
        seconds = time.perf_counter() - began
        result = {"windows": part, "seconds": seconds, "windows_in_recording": total,
                  "upper_estimate_full_minutes": seconds * total / part / 60,
                  "note": "start-up time is scaled up too, so a short trial overestimates"}
        (out / "detection_trial.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return print(json.dumps(result, indent=2))

    # What the saved probabilities depend on.
    source = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "recording_frames": info.frames, "windows": total, "audio": config["audio"],
              "hop_seconds": settings["hop_seconds"], "features": config["features"]}
    window_file, source_file = out / "unit01_window_probabilities.csv", out / "window_source.json"
    blocks = pd.read_csv(outputs / "split_blocks.csv")
    if (not args.force and window_file.exists() and source_file.exists()
            and json.loads(source_file.read_text(encoding="utf-8")) == source):
        print("Using the saved window probabilities")
    else:
        source_file.unlink(missing_ok=True)
        table = window_table(run_model(audio, total, checkpoint, config), blocks, config)
        table.to_csv(window_file, index=False, float_format="%.6g")
        source_file.write_text(json.dumps(source, indent=2), encoding="utf-8")
    windows = pd.read_csv(window_file)

    hits, intervals = merge_windows(windows, settings["threshold"], settings["merge_gap_seconds"])
    hits.to_csv(out / "unit01_candidate_detections.csv", index=False)
    intervals.to_csv(out / "unit01_merged_candidate_intervals.csv", index=False,
                     float_format="%.6g")
    calls = load_annotations(resolve_path(paths["annotations"])).time_s.to_numpy()
    metrics = event_metrics(intervals, calls, blocks, settings["match_tolerances_seconds"])
    metrics.to_csv(out / "event_metrics.csv", index=False)
    matched = match_events(intervals.peak_seconds, np.sort(calls),
                           settings["match_tolerances_seconds"][0]) >= 0
    hour = (intervals.peak_seconds // 3600).astype(int)
    hourly = pd.DataFrame({
        "annotated_calls": pd.Series(calls // 3600).astype(int).value_counts(),
        "intervals": hour.value_counts(), "matched": hour[matched].value_counts(),
        "false_alarms": hour[~matched].value_counts(),
    }).fillna(0).astype(int).rename_axis("hour").reset_index()
    hourly.to_csv(out / "detections_per_hour.csv", index=False)
    lengths = intervals.duration_seconds
    summary = {"windows": len(windows), "windows_at_or_above_threshold": len(hits),
               "threshold": settings["threshold"], "intervals": len(intervals),
               "duration_seconds": {"median": lengths.median(), "mean": lengths.mean(),
                                    "p90": lengths.quantile(0.9), "max": lengths.max()},
               "intervals_of_one_window": int((intervals.window_count == 1).sum())}
    (out / "detection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "detection_config_used.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(metrics.round(3).to_string(index=False))
    print(hourly.to_string(index=False))


if __name__ == "__main__":
    main()
