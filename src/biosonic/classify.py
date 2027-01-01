"""Tentative species prediction with the pretrained AST-BirdSet-XCL model.

The preprocessing repeats the steps used to train the model, taken from the BirdSet
repository (see docs/classifier_notes.md). The default ASTFeatureExtractor is wrong
for this model.
"""

import hashlib

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio


class Preprocessor:
    """Turn audio windows into model input of shape (batch, frames, mel bands)."""

    def __init__(self, settings, source_rate):
        s = self.settings = settings
        self.source_samples = round(s["window_seconds"] * source_rate)
        self.target_samples = round(s["window_seconds"] * s["sample_rate"])
        self.resample = torchaudio.transforms.Resample(source_rate, s["sample_rate"])
        self.power = torchaudio.transforms.Spectrogram(
            n_fft=s["n_fft"], hop_length=s["hop_length"], power=2.0)
        self.mel = torchaudio.transforms.MelScale(
            n_mels=s["n_mels"], sample_rate=s["sample_rate"], n_stft=s["n_fft"] // 2 + 1)

    def one(self, samples):
        """Features of one window. Each window is scaled on its own, so scores never
        depend on which other windows share its batch."""
        s = self.settings
        samples = torch.as_tensor(samples, dtype=torch.float32)
        if samples.shape != (self.source_samples,):
            raise ValueError(f"expected {self.source_samples} mono samples, got {tuple(samples.shape)}")
        wave = self.resample(samples)[: self.target_samples]
        wave = (wave - wave.mean()) / torch.sqrt(wave.var() + 1e-7)
        level = 10 * torch.log10(self.mel(self.power(wave)).clamp(min=s["amin"]))
        level = level.clamp(min=float(level.max()) - s["top_db"])
        level = F.pad(level, (0, s["frames"] - level.shape[1]), value=s["padding_db"])
        return ((level - s["mean"]) / s["std"]).T

    def __call__(self, windows):
        return torch.stack([self.one(w) for w in windows])


def load_classifier(settings, allow_download=False):
    """Return (model, labels). The weights must match the pinned checksum."""
    from huggingface_hub import hf_hub_download
    from transformers import ASTForAudioClassification

    where = dict(revision=settings["revision"], local_files_only=not allow_download)
    weights = hf_hub_download(settings["repository"], "model.safetensors", **where)
    with open(weights, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != settings["weights_sha256"]:
            raise ValueError("The model weights do not match the pinned checksum")
    model = ASTForAudioClassification.from_pretrained(settings["repository"], **where).eval()
    names = model.config.id2label
    return model, [names[i] for i in range(len(names))]


def window_starts(peak, start, end, duration, length):
    """Start times of the windows for one interval, all inside the recording.

    Up to `length` seconds: one window centred on the peak. Longer intervals: evenly
    spaced windows that together cover the interval.
    """
    if duration < length:
        raise ValueError("The recording is shorter than one window")
    if end - start <= length:
        starts = np.array([peak - length / 2])
    else:
        starts = np.linspace(start, end - length, int(np.ceil((end - start) / length)))
    return np.clip(starts, 0, duration - length)


def read_windows(path, starts, length):
    """Audio of each window, without loading the rest of the recording."""
    with sf.SoundFile(str(path)) as f:
        windows = []
        for start in starts:
            f.seek(min(round(start * f.samplerate), f.frames - round(length * f.samplerate)))
            windows.append(f.read(round(length * f.samplerate), dtype="float32"))
    return windows


def predict_scores(model, inputs, batch_size):
    """Sigmoid score of every class for each window. The scores are independent: they
    do not add up to 1 and are not calibrated probabilities."""
    with torch.inference_mode():
        return torch.cat([torch.sigmoid(model(part).logits)
                          for part in inputs.split(batch_size)]).numpy()


def top_labels(scores, labels, count):
    """(label, score) pairs, highest first."""
    return [(labels[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:count]]


def classify_interval(path, row, model, preprocessor, settings, duration):
    """Highest score per class over the windows of one interval."""
    length = settings["window_seconds"]
    starts = window_starts(row.peak_seconds, row.start_seconds, row.end_seconds, duration, length)
    inputs = preprocessor(read_windows(path, starts, length))
    return predict_scores(model, inputs, settings["batch_size"]).max(axis=0)
