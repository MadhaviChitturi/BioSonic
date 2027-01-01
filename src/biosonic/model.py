"""CRNN call detector: convolution blocks, a bidirectional GRU over time, two classes."""

import numpy as np
import torch
from torch import nn


class CRNN(nn.Module):
    """Input (N, 1, mel bands, frames), output (N, 2) logits: background, call."""

    def __init__(self, n_mels, settings):
        super().__init__()
        # Mean and spread of the training features; saved with the weights.
        self.register_buffer("mean", torch.tensor(0.0))
        self.register_buffer("std", torch.tensor(1.0))
        blocks, channels, bands = [], 1, n_mels
        for out, pool in zip(settings["conv_channels"], settings["pools"], strict=True):
            blocks += [nn.Conv2d(channels, out, 3, padding=1, bias=False),
                       nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(tuple(pool))]
            channels, bands = out, bands // pool[0]
        self.conv = nn.Sequential(*blocks)
        self.gru = nn.GRU(channels * bands, settings["gru_hidden"],
                          batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(settings["dropout"])
        self.output = nn.Linear(2 * settings["gru_hidden"], 2)

    def forward(self, x):
        x = self.conv((x - self.mean) / self.std)
        x = self.gru(x.flatten(1, 2).transpose(1, 2))[0]
        # Strongest response over time, because a call fills only part of the clip.
        return self.output(self.dropout(x.amax(dim=1)))


def build_model(config):
    return CRNN(config["features"]["n_mels"], config["model"])


def save_checkpoint(path, model, config, **details):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config, **details}, path)


def load_checkpoint(path):
    """Return the model in evaluation mode and everything saved beside it."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(saved["config"])
    model.load_state_dict(saved["model"])
    return model.eval(), saved


def predict_logits(model, features, batch_size=64):
    """Logits for features of shape (N, mel bands, frames), read in batches."""
    model.eval()
    parts = []
    with torch.inference_mode():
        for i in range(0, len(features), batch_size):
            batch = np.array(features[i:i + batch_size], dtype=np.float32)
            parts.append(model(torch.from_numpy(batch)[:, None]))
    return torch.cat(parts)


def predict_probabilities(model, features, batch_size=64):
    """Call probability for each clip."""
    return predict_logits(model, features, batch_size).softmax(dim=1)[:, 1].numpy()
