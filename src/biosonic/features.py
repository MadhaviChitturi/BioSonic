"""The one feature function shared by training and inference."""

import librosa
import numpy as np


def clip_to_pcen(samples, config):
    """Turn one mono clip into a float32 PCEN Mel feature of shape (bands, frames).

    With the project settings, a 1 s clip at 24 kHz gives (128, 94). The result
    depends only on the samples in the clip, never on audio around it, so a clip
    has the same feature in training and in sliding-window inference.
    """
    sr = config["audio"]["sample_rate"]
    f, p = config["features"], config["features"]["pcen"]
    expected = round(config["audio"]["clip_seconds"] * sr)
    if samples.shape != (expected,):
        raise ValueError(f"expected {expected} mono samples, got shape {samples.shape}")

    mel = librosa.feature.melspectrogram(
        y=samples * np.float32(p["input_scale"]), sr=sr, n_fft=f["n_fft"],
        hop_length=f["hop_length"], n_mels=f["n_mels"], power=f["mel_power"],
    )
    # Same smoothing coefficient as librosa derives from the time constant. It is
    # computed here because the starting state below needs it.
    frames = p["time_constant"] * sr / f["hop_length"]
    b = (np.sqrt(1 + 4 * frames**2) - 1) / (2 * frames**2)
    # Start the smoother at each band's mean level. The default start is far too low
    # for scaled audio and leaves a bright band over the first 0.2 s of every clip.
    start = (1 - b) * mel.mean(axis=1, keepdims=True)
    pcen = librosa.pcen(mel, sr=sr, hop_length=f["hop_length"], gain=p["gain"], bias=p["bias"],
                        power=p["power"], eps=p["eps"], b=b, zi=start)
    return pcen.astype(np.float32)
