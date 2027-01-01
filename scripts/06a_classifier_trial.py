"""Try the species classifier: known birds first, then a small sample of the recording.

Run with --known-birds before anything else. The sample run refuses to start until
that check has been saved with the same model and preprocessing.
"""

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.classify import (Preprocessor, classify_interval, load_classifier, predict_scores,
                               top_labels)
from biosonic.data import load_annotations, load_config, resolve_path
from biosonic.review import spread_sample


def without_ogg_skeleton(data):
    """Drop the Ogg Skeleton metadata stream, which libsndfile cannot read past.
    The audio pages are kept unchanged."""
    pages, position, skeleton = [], 0, None
    while data[position:position + 4] == b"OggS":
        segments = data[position + 26]
        header = position + 27 + segments
        end = header + sum(data[position + 27:header])
        serial = data[position + 14:position + 18]
        if data[header:header + 8] == b"fishead\0":
            skeleton = serial
        if serial != skeleton:
            pages.append(data[position:end])
        position = end
    return b"".join(pages) if skeleton else data


def top_columns(scores, labels, count):
    return {f"{part}_{i}": value for i, pair in enumerate(top_labels(scores, labels, count), 1)
            for part, value in zip(("label", "score"), pair)}


def check_known_birds(config, model, labels, out):
    """Score every whole 5 s window of each labelled recording."""
    settings, rows = config["classifier"], []
    for bird in config["classifier_trial"]["known_birds"]:
        path = resolve_path(config["paths"]["raw_dir"]) / "known_birds" / bird["file"]
        data = path.read_bytes()
        if hashlib.sha1(data).hexdigest() != bird["sha1"]:
            raise SystemExit(f"Checksum mismatch: {path}")
        samples, sr = librosa.load(io.BytesIO(without_ogg_skeleton(data)), sr=None, mono=True)
        size = round(settings["window_seconds"] * sr)
        windows = [samples[i:i + size] for i in range(0, len(samples) - size + 1, size)]
        scores = predict_scores(model, Preprocessor(settings, sr)(windows), settings["batch_size"])
        true = labels.index(bird["label"])
        for name, row in [*((f"{i * settings['window_seconds']:.0f} s", s)
                            for i, s in enumerate(scores)), ("whole recording", scores.max(axis=0))]:
            rows.append({"file": bird["file"], "true_label": bird["label"], "window": name,
                         "rank_of_true_label": int((row > row[true]).sum()) + 1,
                         "score_of_true_label": float(row[true]),
                         **top_columns(row, labels, settings["top_k"])})
    table = pd.DataFrame(rows)
    table.to_csv(out / "known_birds.csv", index=False)
    (out / "known_birds_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(table.round(3).to_string(index=False))


def choose_sample(config, outputs):
    """Seeded candidates and background moments, spread over the night."""
    trial, rng = config["classifier_trial"], np.random.default_rng(config["seed"])
    intervals = pd.read_csv(outputs / "detection" / "unit01_merged_candidate_intervals.csv")
    calls = load_annotations(resolve_path(config["paths"]["annotations"])).time_s.to_numpy()
    intervals["holds_annotated_call"] = [
        bool(((calls >= a) & (calls <= b)).any())
        for a, b in zip(intervals.start_seconds, intervals.end_seconds)]
    pool = intervals.assign(event_seconds=intervals.peak_seconds,
                            probability=intervals.max_probability)
    chosen = spread_sample(pool, trial["candidates"], trial["time_groups"], rng)
    clips = pd.read_csv(resolve_path(config["paths"]["processed_dir"]) / "unit01_clips.csv")
    clips = clips[clips.label == 0].reset_index(drop=True)
    busy = np.concatenate([calls, intervals.start_seconds, intervals.end_seconds])
    quiet = np.array([np.abs(busy - t).min() for t in clips.centre_seconds]) \
        >= trial["background_min_distance_seconds"]
    pool = clips[quiet].assign(event_seconds=clips.centre_seconds, probability=0.0)
    empty = spread_sample(pool, trial["background_clips"], trial["time_groups"], rng)
    columns = ["kind", "id", "start_seconds", "end_seconds", "peak_seconds", "probability", "split",
               "holds_annotated_call"]
    return pd.concat([
        chosen.assign(kind="candidate", id=chosen.candidate_id)[columns],
        empty.assign(kind="background", id=empty.clip_id, start_seconds=empty.centre_seconds - 0.5,
                     end_seconds=empty.centre_seconds + 0.5, peak_seconds=empty.centre_seconds,
                     holds_annotated_call=False)[columns],
    ]).sort_values(["kind", "peak_seconds"], ascending=[False, True]).reset_index(drop=True)


def try_sample(config, model, labels, outputs, out):
    settings = config["classifier"]
    audio = resolve_path(config["paths"]["audio"])
    info = sf.info(str(audio))
    preprocessor, sample, rows = Preprocessor(settings, info.samplerate), choose_sample(config, outputs), []
    began = time.perf_counter()
    for row in sample.itertuples():
        scores = classify_interval(audio, row, model, preprocessor, settings, info.duration)
        rows.append(top_columns(scores, labels, settings["top_k"]))
    seconds = time.perf_counter() - began
    table = pd.concat([sample, pd.DataFrame(rows)], axis=1)
    table.to_csv(out / "trial_predictions.csv", index=False)

    intervals = pd.read_csv(outputs / "detection" / "unit01_merged_candidate_intervals.csv")

    def count_windows(t):
        lengths = t.end_seconds - t.start_seconds
        return int(np.ceil(lengths / settings["window_seconds"]).clip(lower=1).sum())

    total, used = count_windows(intervals), count_windows(sample)
    best = table.groupby("kind").score_1
    summary = {
        "seconds_per_window": seconds / used, "windows_for_all_candidates": total,
        "estimated_hours_on_this_pc": seconds / used * total / 3600,
        "top_score": {k: {"median": float(v.median()), "max": float(v.max())} for k, v in best},
        "share_with_top_score_at_least": {
            str(level): {k: float((v >= level).mean()) for k, v in best}
            for level in (0.05, 0.1, 0.2, 0.3, 0.5)},
    }
    (out / "trial_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table.drop(columns=["start_seconds", "end_seconds"]).round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--known-birds", action="store_true", help="check labelled recordings only")
    args = parser.parse_args()
    config = load_config()
    outputs = resolve_path(config["paths"]["outputs_dir"])
    out = outputs / "classification"
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "known_birds_settings.json"
    if not args.known_birds and (not saved.exists() or json.loads(
            saved.read_text(encoding="utf-8")) != config["classifier"]):
        raise SystemExit("Run --known-birds first with the current classifier settings")
    model, labels = load_classifier(config["classifier"])
    if args.known_birds:
        check_known_birds(config, model, labels, out)
    else:
        try_sample(config, model, labels, outputs, out)
    (out / "trial_config_used.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
