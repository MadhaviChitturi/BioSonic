"""Classify every merged candidate with AST (raw view: all classes). Resumes if stopped.

All species outputs are predicted and unverified. BirdVox has no species labels.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.batch import prediction_rows, score_all
from biosonic.classify import Preprocessor, classify_interval, load_classifier
from biosonic.data import load_config, resolve_path


def main():
    config = load_config()
    settings, run = config["classifier"], config["classify_all"]
    outputs = resolve_path(config["paths"]["outputs_dir"])
    out, audio = outputs / "classification", resolve_path(config["paths"]["audio"])
    table = pd.read_csv(outputs / "detection" / "unit01_merged_candidate_intervals.csv")
    info = sf.info(str(audio))
    model, labels = load_classifier(settings)
    preprocessor = Preprocessor(settings, info.samplerate)
    stamp = {k: settings[k] for k in settings if k != "batch_size"}
    done = score_all(
        table, lambda row: classify_interval(audio, row, model, preprocessor, settings, info.duration),
        out / "all_scores", stamp, run["save_every"], lambda text: print(text, flush=True))

    result = prediction_rows(table, done, labels, settings["top_k"], run["uncertain_below"])
    for name, value in (("model", settings["repository"]), ("revision", settings["revision"]),
                        ("preprocessing_version", settings["preprocessing_version"])):
        result[name] = value
    result.to_csv(out / "raw_predictions.csv", index=False)

    uncertain = int((result.predicted == "uncertain").sum())
    common = result.predicted[result.predicted != "uncertain"].value_counts().head(15)
    summary = {"candidates": len(result), "uncertain": uncertain,
               "uncertain_share": uncertain / len(result),
               "uncertain_below": run["uncertain_below"],
               "most_common_predicted": common.to_dict()}
    (out / "raw_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "classify_config_used.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(result.score_1, bins=40, range=(0, 1))
    axes[0].axvline(run["uncertain_below"], color="black", linestyle="--")
    axes[0].set(xlabel="top score (not a probability)", ylabel="candidates")
    axes[1].barh(common.index[::-1], common.values[::-1])
    axes[1].set(xlabel="candidates", ylabel="eBird code (all classes)")
    figure.suptitle(f"Predicted (unverified), raw view. Uncertain: {uncertain} of {len(result)}")
    figure.tight_layout()
    figure.savefig(out / "raw_predictions.png", dpi=120)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
