"""Phase 7: map every model class to eBird/Clements names."""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.classify import load_classifier
from biosonic.data import load_config, resolve_path
from biosonic.taxonomy import map_labels


def main():
    config = load_config()
    settings = config["taxonomy"]
    outputs = resolve_path(config["paths"]["outputs_dir"])
    out = outputs / "taxonomy"
    out.mkdir(parents=True, exist_ok=True)
    official = pd.read_csv(resolve_path(config["paths"]["raw_dir"]) / settings["file"],
                           encoding="utf-8-sig")
    older = pd.read_csv(resolve_path(settings["older_copy"]))
    labels = load_classifier(config["classifier"])[1]
    table = map_labels(labels, official, older, settings["version"])
    table.to_csv(out / "taxonomy_mapping.csv", index=False)

    unmapped = set(table.original_label[table.status == "unmapped"])
    in_predictions = {}
    for view in ("raw", "regional"):
        result = pd.read_csv(outputs / "classification" / f"{view}_predictions.csv")
        top5 = result[[f"label_{i}" for i in range(1, 6)]].stack()
        in_predictions[view] = {
            "as_predicted": {k: int(v) for k, v in
                             result.predicted[result.predicted.isin(unmapped)].value_counts().items()},
            "in_top_5": {k: int(v) for k, v in top5[top5.isin(unmapped)].value_counts().items()},
        }
    summary = {"model_classes": len(labels), "taxonomy_version": settings["version"],
               "status": table.status.value_counts().to_dict(),
               "unmapped_in_predictions": in_predictions}
    (out / "taxonomy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "taxonomy_config_used.yaml").write_text(
        yaml.safe_dump({"taxonomy": settings, "classifier": config["classifier"]}), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
