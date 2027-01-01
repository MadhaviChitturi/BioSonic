"""Train the CRNN detector. Run with --check first: overfit test and epoch timing only.

Uses the training and validation splits. The test split is never read here.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_config, resolve_path
from biosonic.model import build_model, save_checkpoint
from biosonic.training import (class_weights, load_split, loss_and_accuracy, set_input_scale,
                               train_epoch)


def start(config, features):
    """Fresh model, optimiser and shuffling order, all from the fixed seed."""
    torch.manual_seed(config["seed"])
    model = build_model(config)
    set_input_scale(model, features)
    optimiser = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"],
                                 weight_decay=config["training"]["weight_decay"])
    return model, optimiser, torch.Generator().manual_seed(config["seed"])


def check(config, x, y, x_val, y_val, out):
    t = config["training"]
    rng = np.random.default_rng(config["seed"])
    half = t["overfit_clips"] // 2
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), half, replace=False) for c in (0, 1)])
    model, optimiser, order = start(config, x)
    for _ in range(t["overfit_steps"]):
        train_epoch(model, optimiser, x[rows], y[rows], class_weights(y[rows]), len(rows), order)
    loss, accuracy = loss_and_accuracy(model, x[rows], y[rows], class_weights(y[rows]))

    model, optimiser, order = start(config, x)
    began = time.perf_counter()
    train_epoch(model, optimiser, x, y, class_weights(y), t["batch_size"], order)
    loss_and_accuracy(model, x, y, class_weights(y))
    loss_and_accuracy(model, x_val, y_val, class_weights(y))
    seconds = time.perf_counter() - began
    result = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "overfit_clips": len(rows), "overfit_steps": t["overfit_steps"],
        "overfit_loss": loss, "overfit_accuracy": accuracy,
        "epoch_seconds": seconds, "expected_total_minutes": seconds * t["epochs"] / 60,
    }
    (out / "training_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def plot_history(history, best_epoch, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("loss", "accuracy")):
        ax.plot(history.epoch, history[f"train_{name}"], marker="o", ms=3, label="Train")
        ax.plot(history.epoch, history[f"val_{name}"], marker="o", ms=3, label="Validation")
        ax.axvline(best_epoch, color="grey", ls="--", lw=1, label="Chosen epoch")
        ax.set(xlabel="Epoch", ylabel=name.capitalize())
        ax.legend()
    fig.suptitle("CRNN learning curves (both measured after each epoch, dropout off)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="overfit test and timing only")
    args = parser.parse_args()
    config = load_config()
    out = resolve_path(config["paths"]["outputs_dir"]) / "detection"
    out.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    _, x, y = load_split(config, "train")
    _, x_val, y_val = load_split(config, "val")
    if args.check:
        return check(config, x, y, x_val, y_val, out)

    t, weights = config["training"], class_weights(y)
    model, optimiser, order = start(config, x)
    checkpoint = resolve_path(config["paths"]["models_dir"]) / "crnn_birdvox_unit01.pth"
    history, best, best_epoch = [], np.inf, 0
    for epoch in range(1, t["epochs"] + 1):
        began = time.perf_counter()
        running = train_epoch(model, optimiser, x, y, weights, t["batch_size"], order)
        train_loss, train_accuracy = loss_and_accuracy(model, x, y, weights)
        val_loss, val_accuracy = loss_and_accuracy(model, x_val, y_val, weights)
        history.append({"epoch": epoch, "running_train_loss": running,
                        "train_loss": train_loss, "val_loss": val_loss,
                        "train_accuracy": train_accuracy, "val_accuracy": val_accuracy,
                        "seconds": time.perf_counter() - began})
        print({k: round(v, 4) for k, v in history[-1].items()}, flush=True)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            save_checkpoint(checkpoint, model, config, epoch=epoch, val_loss=val_loss)
        if epoch == 1 and history[0]["seconds"] * t["epochs"] / 60 > t["max_minutes"]:
            raise SystemExit("Training would take over the allowed time; use a GPU instead")
    history = pd.DataFrame(history)
    history["chosen"] = history.epoch == best_epoch
    history.to_csv(out / "training_history.csv", index=False)
    plot_history(history, best_epoch, out / "learning_curves.png")
    (out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Best epoch {best_epoch}, validation loss {best:.4f}, saved to {checkpoint}")


if __name__ == "__main__":
    main()
