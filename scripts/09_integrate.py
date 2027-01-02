"""Phase 9: combine detection, prediction, taxonomy and review into one table."""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_config, resolve_path
from biosonic.integrate import dictionary, integrate, validate


def versions(config):
    """(classifier version, detector version) used for the saved results."""
    c = config["classifier"]
    source = resolve_path(config["paths"]["outputs_dir"]) / "detection" / "window_source.json"
    checkpoint = json.loads(source.read_text(encoding="utf-8"))["checkpoint_sha256"]
    return (f"{c['repository']}@{c['revision'][:7]}; {c['preprocessing_version']}", checkpoint[:8])


def load_inputs(config):
    outputs = resolve_path(config["paths"]["outputs_dir"])
    return (pd.read_csv(outputs / "taxonomy" / "taxonomy_mapping.csv", keep_default_na=False),
            pd.read_csv(outputs / "review" / "review_joined.csv"))


def main():
    config = load_config()
    outputs = resolve_path(config["paths"]["outputs_dir"])
    out = outputs / "final"
    out.mkdir(parents=True, exist_ok=True)
    intervals = pd.read_csv(outputs / "detection" / "unit01_merged_candidate_intervals.csv")
    predictions = pd.read_csv(outputs / "classification" / "regional_predictions.csv")
    mapping, review = load_inputs(config)
    table = integrate(intervals, predictions, mapping, review, *versions(config),
                      config["integration"]["review_match_seconds"])

    summary = json.loads((outputs / "detection" / "detection_summary.json").read_text(encoding="utf-8"))
    counts = {"detection summary": summary["intervals"]}
    for path in sorted((outputs / "phenology").glob("activity_*.csv")):
        counts[f"phenology {path.name}"] = int(pd.read_csv(path).candidates.sum())
    if len(counts) == 1:
        raise SystemExit("Missing phenology files; run the phenology step first")
    checks = validate(table, intervals, counts)

    table.to_csv(out / "unit01_integrated_results.csv", index=False)
    dictionary().to_csv(out / "data_dictionary.csv", index=False)
    (out / "validation.json").write_text(json.dumps(
        {"rows": len(table), "checks": checks,
         "review_status": table.review_status.value_counts().to_dict(),
         "reviewed_clips_carried_over": int((table.review_clip_id != "").sum()),
         "reviewed_clips_in_total": len(review)}, indent=2), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print((out / "validation.json").read_text(encoding="utf-8"))
    if not all(checks.values()):
        raise SystemExit("Validation failed")


if __name__ == "__main__":
    main()
