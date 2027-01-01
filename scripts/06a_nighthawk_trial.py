"""Try Nighthawk on known birds and on the same clips as the AST trial, side by side."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import librosa
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_config, resolve_path
from biosonic.nighthawk import cut_clip, prediction_table, run_nighthawk


def known_birds(config):
    spec = importlib.util.spec_from_file_location(
        "ast_trial", Path(__file__).with_name("06a_classifier_trial.py"))
    ast_trial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ast_trial)
    folder = resolve_path(config["paths"]["raw_dir"]) / "known_birds"
    for bird in config["classifier_trial"]["known_birds"]:
        data = ast_trial.without_ogg_skeleton((folder / bird["file"]).read_bytes())
        yield bird, librosa.load(io.BytesIO(data), sr=None, mono=True)


def main():
    config = load_config()
    settings, out = config["nighthawk"], resolve_path(config["paths"]["outputs_dir"]) / "classification"
    audio = resolve_path(config["paths"]["audio"])
    ast = pd.read_csv(out / "trial_predictions.csv")
    clips, peaks = {}, {}
    for row in ast.itertuples():
        samples, sr, start = cut_clip(audio, row.start_seconds, row.end_seconds,
                                      settings["margin_seconds"])
        clips[row.id], peaks[row.id] = (samples, sr), row.peak_seconds - start
    birds = dict((bird["label"], (bird, clip)) for bird, clip in known_birds(config))
    raw = run_nighthawk({**clips, **{k: clip for k, (_, clip) in birds.items()}}, settings)
    (out / "nighthawk_trial_raw.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")

    rows = []
    for result in raw["results"]:
        if result["id"] in birds:
            found = pd.Series([d["predicted_category"] for d in result["detections"]], dtype=object)
            rows.append({"true_label": result["id"],
                         "species_known_to_nighthawk": result["id"] in raw["classes"]["species"],
                         "windows": result["windows"],
                         "detections": "; ".join(f"{k} x{v}" for k, v in found.value_counts().items()),
                         "top_species_scores": "; ".join(
                             f"{k} {v:.2f}" for k, v in result["scores"]["species"][:3])})
    birds_table = pd.DataFrame(rows)
    birds_table.to_csv(out / "nighthawk_known_birds.csv", index=False)

    raw["results"] = [r for r in raw["results"] if r["id"] in clips]
    table = ast[["kind", "id", "peak_seconds", "split", "holds_annotated_call", "label_1", "score_1"]] \
        .rename(columns={"label_1": "ast_label", "score_1": "ast_score"}) \
        .merge(prediction_table(raw, peaks), on="id", validate="1:1")
    table.to_csv(out / "nighthawk_trial_predictions.csv", index=False)
    counts = table.groupby(["kind", "level"]).size()
    windows = sum(r["windows"] for r in raw["results"])
    summary = {
        "decision_level_counts": {f"{k}: {v}": int(n) for (k, v), n in counts.items()},
        "with_annotated_call": int((table.holds_annotated_call).sum()),
        "with_annotated_call_and_a_decision": int(
            (table.holds_annotated_call & (table.level != "none")).sum()),
        "seconds_all_clips_and_birds": raw["seconds"], "windows_trial_clips": windows,
    }
    (out / "nighthawk_trial_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "nighthawk_config_used.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(birds_table.to_string(index=False), "\n")
    print(table.drop(columns=["split"]).round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
