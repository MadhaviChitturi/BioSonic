"""Run Nighthawk on short WAV files. Runs inside .venv-nighthawk, not the main environment.

Usage: python nighthawk_runner.py job.json result.json

Decisions come from Nighthawk's own code. The best score of every class is saved as
well, so candidates below the threshold can still be inspected.
"""

import importlib.metadata
import json
import sys
import time

import numpy as np
import pandas as pd

import nighthawk.detector as detector
import nighthawk.run_reconstructed_model as rules

LEVELS = ("order", "family", "group", "species")


class RecordingModel:
    """Pass calls on to the model and keep its outputs, so it runs only once per window."""

    def __init__(self, model):
        self.model, self.outputs = model, []

    def __call__(self, samples):
        result = self.model(samples)
        self.outputs.append([np.asarray(level).reshape(-1) for level in result])
        return result


def allowed_classes(paths, ap_mask):
    """Class names per level, and which of them pass the authors' test-score limit."""
    names, allowed = {}, {}
    files = dict(order=paths.orders, family=paths.families, group=paths.groups, species=paths.species)
    for level in LEVELS:
        names[level] = [line.strip() for line in open(files[level], encoding="utf-8") if line.strip()]
        table = pd.read_csv(paths.test_set_performance / f"taxon_summary_{level}.csv", index_col=0)
        good = set(table.index[table.ap_masked >= ap_mask])
        allowed[level] = np.array([name in good for name in names[level]])
    return names, allowed


def main():
    job = json.load(open(sys.argv[1], encoding="utf-8"))
    version = importlib.metadata.version("nighthawk")
    if version != job["version"]:
        raise SystemExit(f"Nighthawk {version} is installed, the config asks for {job['version']}")
    model, paths = RecordingModel(detector._load_model()), detector._get_configuration_file_paths()
    names, allowed = allowed_classes(paths, job["ap_mask"])
    calibration = rules.load_calibrations(paths.calibrators)
    results, began = [], time.perf_counter()
    for clip in job["clips"]:
        model.outputs = []
        detections, _ = detector._run_detector_on_file(
            clip["path"], model, paths, job["hop_percent"], job["threshold_percent"],
            merge_overlaps=True, drop_uncertain=True, mask_ap_threshold=job["ap_mask"],
            return_tax_level_detections=False, do_calibration=True, quiet=True)
        scores = {}
        for i, level in enumerate(LEVELS):
            values = rules.sigmoid(np.array([output[i] for output in model.outputs]))
            best = {name: max(float(calibration[name].predict(v)) for v in values[:, j])
                    for j, name in enumerate(names[level]) if allowed[level][j]}
            scores[level] = sorted(best.items(), key=lambda pair: -pair[1])[:5]
        found = [{k: None if pd.isna(v) else v for k, v in row.items()}
                 for row in detections.drop(columns=["path", "filename"]).to_dict("records")]
        results.append({"id": clip["id"], "windows": len(model.outputs), "scores": scores,
                        "detections": found})
    json.dump({"version": version, "seconds": time.perf_counter() - began,
               "classes": {k: [n for n, ok in zip(names[k], allowed[k]) if ok] for k in LEVELS},
               "results": results}, open(sys.argv[2], "w", encoding="utf-8"), indent=1,
              default=float)


if __name__ == "__main__":
    main()
