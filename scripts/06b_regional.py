"""Regional view of the saved AST scores, plus a rough call-frequency check.

Run after 06_classify.py. All species outputs are predicted and unverified.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.batch import load_parts, prediction_rows
from biosonic.classify import load_classifier
from biosonic.data import load_config, resolve_path
from biosonic.regional import read_barchart, regional_species


def main():
    config = load_config()
    settings, run, region = config["classifier"], config["classify_all"], config["regional"]
    outputs = resolve_path(config["paths"]["outputs_dir"])
    out = outputs / "classification"
    species, unmatched = regional_species(
        read_barchart(resolve_path(config["paths"]["raw_dir"]) / region["species_file"],
                      region["month"]),
        pd.read_csv(resolve_path(region["taxonomy"])), region["min_frequency"], region["older_names"])
    labels = load_classifier(settings)[1]
    species["in_model"] = species.code.isin(labels)
    species.to_csv(out / "regional_species.csv", index=False)
    if "--list-only" in sys.argv:
        print(f"{len(species)} species expected, {int(species.in_model.sum())} of them in the model")
        print("Names not matched:", unmatched)
        return

    table = pd.read_csv(outputs / "detection" / "unit01_merged_candidate_intervals.csv")
    done = load_parts(out / "all_scores")
    if len(done) != len(table):
        raise SystemExit(f"Only {len(done)} of {len(table)} candidates are scored so far")
    keep = [i for i, label in enumerate(labels) if label in set(species.code)]
    codes = [labels[i] for i in keep]
    result = prediction_rows(table, {k: v[keep] for k, v in done.items()}, codes,
                             settings["top_k"], run["uncertain_below"])
    group = dict(zip(species.code, species.group))
    names = dict(zip(species.code, species.name))
    result["predicted_name"] = result.predicted.map(names).fillna("uncertain")
    result["group"] = result.predicted.map(group).fillna("uncertain")
    result.to_csv(out / "regional_predictions.csv", index=False)

    # Call frequency measured at annotated calls inside each candidate (median if several)
    calls = pd.read_csv(outputs / "eda" / "annotation_vs_audio.csv")
    frequency = [calls.measured_freq_hz[calls.time_s.between(r.start_seconds, r.end_seconds)].median()
                 for r in result.itertuples()]
    result["measured_freq_hz"] = frequency
    check = (result.dropna(subset=["measured_freq_hz"]).groupby("group").measured_freq_hz
             .describe()[["count", "25%", "50%", "75%"]])
    check.to_csv(out / "frequency_by_group.csv")

    uncertain = int((result.predicted == "uncertain").sum())
    common = result.predicted_name[result.predicted != "uncertain"].value_counts().head(15)
    summary = {"candidates": len(result), "uncertain": uncertain,
               "uncertain_share": uncertain / len(result), "species_in_view": len(codes),
               "unmatched_names": unmatched, "groups": result.group.value_counts().to_dict(),
               "most_common_predicted": common.to_dict()}
    (out / "regional_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].hist(result.score_1, bins=40, range=(0, 1))
    axes[0].axvline(run["uncertain_below"], color="black", linestyle="--")
    axes[0].set(xlabel="top score (not a probability)", ylabel="candidates")
    axes[1].barh(common.index[::-1], common.values[::-1])
    axes[1].set(xlabel="candidates")
    order = [g for g in ("thrush", "warbler", "sparrow", "other", "uncertain") if g in set(check.index)]
    axes[2].boxplot([result.measured_freq_hz[(result.group == g) & result.measured_freq_hz.notna()]
                     for g in order])
    axes[2].set_xticks(np.arange(1, len(order) + 1), order)
    axes[2].set(ylabel="measured call frequency (Hz)")
    figure.suptitle(f"Predicted (unverified), regional view. Uncertain: {uncertain} of {len(result)}")
    figure.tight_layout()
    figure.savefig(out / "regional_predictions.png", dpi=120)
    print(json.dumps(summary, indent=2))
    print(check.round(0).to_string())


if __name__ == "__main__":
    main()
