"""Data loading, training steps, baseline and clip-level metrics for the detector."""

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.functional import cross_entropy

from biosonic.data import resolve_path
from biosonic.model import predict_logits


def load_split(config, split):
    """Clip table, features and labels of one split."""
    folder = resolve_path(config["paths"]["processed_dir"])
    clips = pd.read_csv(folder / "unit01_clips.csv")
    features = np.load(folder / "unit01_X_pcen.npy", mmap_mode="r")
    labels = np.load(folder / "unit01_y_labels.npy")
    if not len(clips) == len(features) == len(labels) or (labels != clips.label).any():
        raise ValueError("Clip table, features and labels do not match; rebuild the dataset")
    rows = np.flatnonzero(clips.split == split)
    return clips.iloc[rows].reset_index(drop=True), features[rows], labels[rows]


def class_weights(labels):
    """Weights that give both classes equal total influence."""
    counts = np.bincount(labels, minlength=2)
    return torch.tensor(len(labels) / (2 * counts), dtype=torch.float32)


def set_input_scale(model, features):
    model.mean.fill_(float(features.mean(dtype=np.float64)))
    model.std.fill_(float(features.std(dtype=np.float64)))


def train_epoch(model, optimiser, features, labels, weights, batch_size, generator):
    """One pass in random order. Returns the mean loss seen while learning."""
    model.train()
    total = 0.0
    for rows in torch.randperm(len(labels), generator=generator).split(batch_size):
        rows = rows.numpy()
        optimiser.zero_grad()
        loss = cross_entropy(model(torch.from_numpy(features[rows])[:, None]),
                             torch.from_numpy(labels[rows]), weight=weights)
        loss.backward()
        optimiser.step()
        total += loss.item() * len(rows)
    return total / len(labels)


def loss_and_accuracy(model, features, labels, weights):
    logits, target = predict_logits(model, features), torch.from_numpy(labels)
    return (cross_entropy(logits, target, weight=weights).item(),
            (logits.argmax(1) == target).float().mean().item())


BASELINES = {
    "baseline_band_mean": lambda x: x.mean(axis=2),
    "baseline_band_mean_max": lambda x: np.concatenate([x.mean(axis=2), x.max(axis=2)], axis=1),
}


def baseline_probabilities(name, train_features, train_labels, features):
    """Logistic regression on per-band summaries, fitted on the training split."""
    summary = BASELINES[name]
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=5000))
    model.fit(summary(train_features), train_labels)
    return model.predict_proba(summary(features))[:, 1]


def clip_metrics(labels, probabilities, threshold):
    """Scores for the call class; a clip is a call at or above the threshold."""
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "calls": tp + fn, "background": tn + fp, "threshold": threshold,
        "precision": precision, "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "average_precision": float(average_precision_score(labels, probabilities)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
