"""Clip-level evaluation of the CRNN and the baselines on one split.

The test split may be evaluated once, after every choice is final: the script
refuses to run it again while the saved test results exist.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_config, resolve_path
from biosonic.model import load_checkpoint, predict_probabilities
from biosonic.training import BASELINES, baseline_probabilities, clip_metrics, load_split


def plot_precision_recall(labels, table, metrics, threshold, split, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, scores in metrics.items():
        precision, recall, _ = precision_recall_curve(labels, table[name])
        line, = ax.plot(recall, precision, label=f"{name} (AP {scores['average_precision']:.3f})")
        ax.plot(scores["recall"], scores["precision"], "o", color=line.get_color())
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0.45, 1.01),
           title=f"{split} clips (dots: threshold {threshold})")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_errors(errors, features, config, title, path):
    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(errors):]:
        ax.axis("off")
    for ax, (row, clip) in zip(axes.flat, errors.iterrows()):
        ax.imshow(features[row], origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=2.5,
                  extent=(0, config["audio"]["clip_seconds"], 0, config["features"]["n_mels"]))
        ax.set_title(f"{clip.centre_seconds:.1f} s, p(call) {clip.crnn:.3f}", fontsize=9)
    fig.supxlabel("Seconds")
    fig.supylabel("Mel band")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    split = parser.parse_args().split
    current = load_config()
    out = resolve_path(current["paths"]["outputs_dir"]) / "detection"
    result_file = out / f"metrics_{split}.json"
    if split == "test" and result_file.exists():
        raise SystemExit(f"The test split was already evaluated: see {result_file}")

    checkpoint = resolve_path(current["paths"]["models_dir"]) / "crnn_birdvox_unit01.pth"
    model, saved = load_checkpoint(checkpoint)
    config = saved["config"]
    for section in ("features", "clips", "split", "audio"):
        if config[section] != current[section]:
            raise SystemExit(f"Config section '{section}' changed since training")
    torch.use_deterministic_algorithms(True)
    threshold = current["inference"]["threshold"]

    clips, x, y = load_split(config, split)
    _, x_train, y_train = load_split(config, "train")
    table = clips.copy()
    table["crnn"] = predict_probabilities(model, x)
    for name in BASELINES:
        table[name] = baseline_probabilities(name, x_train, y_train, x)
    metrics = {n: clip_metrics(y, table[n].to_numpy(), threshold) for n in ("crnn", *BASELINES)}

    out.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps({
        "split": split, "checkpoint_epoch": saved["epoch"],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "models": metrics}, indent=2), encoding="utf-8")
    table.to_csv(out / f"clip_predictions_{split}.csv", index=False)
    plot_precision_recall(y, table, metrics, threshold, split, out / f"precision_recall_{split}.png")
    called, count = table.crnn >= threshold, current["evaluation"]["error_examples"]
    for kind, wrong, lowest in (("false_positives", called & (y == 0), False),
                                ("false_negatives", ~called & (y == 1), True)):
        worst = table[wrong].sort_values("crnn", ascending=lowest).head(count)
        plot_errors(worst, x, config, f"Most confident CRNN {kind.replace('_', ' ')}, {split} "
                    f"({len(worst)} of {int(wrong.sum())})", out / f"{kind}_{split}.png")
    print(pd.DataFrame(metrics).T.to_string())
    per_block = table.assign(right=called == (y == 1)).groupby("block").right.agg(["mean", "size"])
    print("CRNN accuracy per block\n" + per_block.T.round(3).to_string())


if __name__ == "__main__":
    main()
