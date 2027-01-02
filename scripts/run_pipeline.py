"""Run the whole pipeline, one step, or a 10-minute demo.

  run_pipeline.py --list          show the steps and whether their results exist
  run_pipeline.py --all           run every step that has no results yet
  run_pipeline.py --step detect   run one step
  run_pipeline.py --demo          detect and classify 10 minutes, into outputs/demo
Add --force to run a finished step again.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_annotations, load_config, resolve_path

SCRIPTS = Path(__file__).resolve().parent
O = "{outputs}/"
CANDIDATES = O + "detection/unit01_merged_candidate_intervals.csv"
CHECKPOINT = "{models}/crnn_birdvox_unit01.pth"

# name: (command, files needed, files made)
STEPS = {
    "check": (["01_check_data.py"], ["{audio}", "{annotations}"], [O + "eda/data_check.json"]),
    "explore": (["01b_explore_data.py"], ["{audio}", "{annotations}"],
                [O + "eda/sound_level.csv", O + "eda/annotation_vs_audio.csv"]),
    "clips": (["02_build_clips.py"], ["{audio}", "{annotations}"],
              ["{processed}/unit01_clips.csv", O + "split_blocks.csv"]),
    "train": (["03_train.py"], ["{processed}/unit01_clips.csv"], [CHECKPOINT]),
    "evaluate": (["04_evaluate.py", "--split", "val"], [CHECKPOINT], [O + "detection/metrics_val.json"]),
    "test": (["04_evaluate.py", "--split", "test"], [CHECKPOINT], [O + "detection/metrics_test.json"]),
    "detect": (["05_detect.py"], ["{audio}", CHECKPOINT, O + "split_blocks.csv"], [CANDIDATES]),
    "threshold": (["05c_threshold_analysis.py"],
                  [O + "review/review_answers.csv", O + "review/error_causes.csv",
                   O + "detection/unit01_window_probabilities.csv"],
                  [O + "review/threshold_sweep_val.csv", O + "review/review_joined.csv"]),
    "classify": (["06_classify.py"], ["{audio}", CANDIDATES], [O + "classification/raw_predictions.csv"]),
    "regional": (["06b_regional.py"],
                 [O + "classification/raw_predictions.csv", "{raw}/{barchart}", "{names}",
                  O + "eda/annotation_vs_audio.csv"],
                 [O + "classification/regional_predictions.csv",
                  O + "classification/regional_species.csv"]),
    "taxonomy": (["07_taxonomy.py"],
                 ["{raw}/{taxonomy}", O + "classification/regional_predictions.csv"],
                 [O + "taxonomy/taxonomy_mapping.csv"]),
    "phenology": (["08_phenology.py"],
                  [CANDIDATES, O + "classification/regional_predictions.csv",
                   O + "eda/sound_level.csv"], [O + "phenology/phenology_summary.json"]),
    "integrate": (["09_integrate.py"],
                  [CANDIDATES, O + "classification/regional_predictions.csv",
                   O + "taxonomy/taxonomy_mapping.csv", O + "review/review_joined.csv",
                   O + "phenology/phenology_summary.json"],
                  [O + "final/unit01_integrated_results.csv", O + "final/validation.json"]),
}
NEVER_FORCED = {"train": "would replace the trained detector", "test": "the test split is scored once"}


def paths_of(names, config):
    p = config["paths"]
    values = {"outputs": p["outputs_dir"], "models": p["models_dir"], "raw": p["raw_dir"],
              "processed": p["processed_dir"], "audio": p["audio"], "annotations": p["annotations"],
              "barchart": config["regional"]["species_file"], "names": config["regional"]["taxonomy"],
              "taxonomy": config["taxonomy"]["file"]}
    return [resolve_path(n.format(**values)) for n in names]


def require(files):
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit("Missing file(s), cannot continue:\n  " + "\n  ".join(missing))


def run_step(name, config, force):
    command, needs, makes = STEPS[name]
    done = all(f.exists() for f in paths_of(makes, config))
    if done and not (force and name not in NEVER_FORCED):
        why = f" ({NEVER_FORCED[name]})" if force else ""
        return print(f"[{name}] skipped, results exist{why}", flush=True)
    require(paths_of(needs, config))
    print(f"[{name}] running", flush=True)
    extra = ["--force"] if name == "detect" and force else []
    if subprocess.run([sys.executable, str(SCRIPTS / command[0]), *command[1:], *extra]).returncode:
        raise SystemExit(f"Step '{name}' failed; later steps were not run")


def run_demo(config, force):
    """The same functions as the full run, on one stretch of audio."""
    settings = config["demo"]
    outputs = resolve_path(config["paths"]["outputs_dir"])
    out = outputs / "demo"
    result_file = out / "demo_integrated_results.csv"
    if result_file.exists() and not force:
        return print(f"Demo results exist in {out}; add --force to run it again")
    audio, checkpoint = paths_of(["{audio}", CHECKPOINT], config)
    mapping_file = outputs / "taxonomy" / "taxonomy_mapping.csv"
    species_file = outputs / "classification" / "regional_species.csv"
    review_file = outputs / "review" / "review_joined.csv"
    require([audio, checkpoint, mapping_file, species_file, review_file, outputs / "split_blocks.csv",
             *paths_of(["{annotations}"], config),
             outputs / "detection" / "window_source.json"])

    from biosonic.batch import prediction_rows
    from biosonic.classify import Preprocessor, classify_interval, load_classifier
    from biosonic.detect import chunk_features, merge_windows, split_at
    from biosonic.integrate import integrate, validate
    from biosonic.model import load_checkpoint, predict_probabilities
    from biosonic.phenology import bin_table

    spec = importlib.util.spec_from_file_location("step9", SCRIPTS / "09_integrate.py")
    step9 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step9)

    start, seconds = settings["start_seconds"], 60 * settings["minutes"]
    hop, length = config["inference"]["hop_seconds"], config["audio"]["clip_seconds"]
    first, count = round(start / hop), int((seconds - length) / hop) + 1
    print(f"[demo] detecting {settings['minutes']} minutes from {start} s", flush=True)
    model, saved = load_checkpoint(checkpoint)
    for section in ("audio", "features"):
        if saved["config"][section] != config[section]:
            raise SystemExit(f"Config section '{section}' changed since training")
    probability = predict_probabilities(model, chunk_features(audio, first, count, config))
    begin = (first + np.arange(count)) * hop
    windows = pd.DataFrame({"window": first + np.arange(count), "start_seconds": begin,
                            "end_seconds": begin + length, "centre_seconds": begin + length / 2,
                            "probability": probability})
    windows["split"] = split_at(windows.centre_seconds, pd.read_csv(outputs / "split_blocks.csv"))
    _, intervals = merge_windows(windows, config["inference"]["threshold"],
                                 config["inference"]["merge_gap_seconds"])
    if intervals.empty:
        raise SystemExit("No candidates in the demo range")
    intervals["candidate_id"] = [f"demo_c{i + 1:05d}" for i in range(len(intervals))]

    print(f"[demo] classifying {len(intervals)} candidates (a few seconds each)", flush=True)
    classifier, labels = load_classifier(config["classifier"])
    preprocessor = Preprocessor(config["classifier"], sf.info(str(audio)).samplerate)
    species = pd.read_csv(species_file)
    keep = [i for i, label in enumerate(labels) if label in set(species.code)]
    scores = {}
    for number, row in enumerate(intervals.itertuples(), 1):
        scores[row.candidate_id] = classify_interval(
            audio, row, classifier, preprocessor, config["classifier"],
            sf.info(str(audio)).duration)[keep]
        if number % 10 == 0:
            print(f"[demo] {number} of {len(intervals)}", flush=True)
    predictions = prediction_rows(intervals, scores, [labels[i] for i in keep],
                                  config["classifier"]["top_k"], config["classify_all"]["uncertain_below"])
    predictions["group"] = predictions.predicted.map(
        dict(zip(species.code, species.group))).fillna("uncertain")

    mapping, review = step9.load_inputs(config)
    table = integrate(intervals, predictions, mapping, review, *step9.versions(config),
                      config["integration"]["review_match_seconds"])
    calls = load_annotations(resolve_path(config["paths"]["annotations"])).time_s.to_numpy()
    calls = calls[(calls >= start) & (calls < start + seconds)]
    activity = bin_table(intervals.peak_seconds - start, calls - start, seconds, 60)
    checks = validate(table, intervals, {"activity bins": int(activity.candidates.sum())})

    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(result_file, index=False)
    activity.to_csv(out / "demo_activity_1min.csv", index=False, float_format="%.6g")
    summary = {"start_seconds": start, "minutes": settings["minutes"], "candidates": len(table),
               "annotated_calls": len(calls),
               "uncertain": int((table.predicted_label == "uncertain").sum()), "checks": checks}
    (out / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not all(checks.values()):
        raise SystemExit("Validation failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--all", action="store_true")
    what.add_argument("--step", choices=list(STEPS))
    what.add_argument("--demo", action="store_true")
    what.add_argument("--list", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config()
    if args.list:
        for name, (_, _, makes) in STEPS.items():
            done = all(f.exists() for f in paths_of(makes, config))
            print(f"{name:10} {'done' if done else 'not run'}")
    elif args.demo:
        run_demo(config, args.force)
    else:
        for name in STEPS if args.all else [args.step]:
            run_step(name, config, args.force)


if __name__ == "__main__":
    main()
