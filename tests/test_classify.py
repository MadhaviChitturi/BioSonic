from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from biosonic.classify import (Preprocessor, predict_scores, read_windows, top_labels,
                               window_starts)
from biosonic.data import load_config

SETTINGS = load_config()["classifier"]
SR = 24000


def noise(seed=0, sr=SR):
    return np.random.default_rng(seed).normal(0, 0.01, 5 * sr).astype("float32")


def reference(wave):
    """BirdSet's steps written out separately, for audio that is already at 32 kHz."""
    import torchaudio

    wave = torch.tensor(wave)[None, None]
    wave = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
    spec = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=320, power=2.0)(wave)
    spec = torchaudio.transforms.MelScale(n_mels=128, sample_rate=32000, n_stft=513)(spec)
    db = 10 * torch.log10(torch.maximum(spec, torch.tensor(1e-10)))
    db = torch.maximum(db, db.max() - 80)
    db = torch.nn.functional.pad(db, (0, 1024 - db.shape[3], 0, 0), value=-80.0)
    return ((db - -4.268) / 4.569).squeeze(1).transpose(1, 2)


def test_input_matches_birdset_steps():
    wave = noise(sr=32000)
    torch.testing.assert_close(Preprocessor(SETTINGS, 32000)([wave]), reference(wave))


def test_input_shape_and_right_padding():
    x = Preprocessor(SETTINGS, SR)([noise(), noise(1)])
    assert x.shape == (2, 1024, 128)
    assert torch.allclose(x[:, 501:], torch.tensor((-80 + 4.268) / 4.569))
    assert not torch.allclose(x[:, 500], x[:, 501])


def test_volume_does_not_matter_and_windows_are_independent():
    p = Preprocessor(SETTINGS, SR)
    alone, loud = p([noise()])[0], p([noise(1) * 50, noise()])[1]
    torch.testing.assert_close(alone, loud)
    torch.testing.assert_close(p([noise() * 0.5])[0], alone, atol=0.02, rtol=0)


def test_tone_lands_in_the_right_band_after_resampling():
    tone = 0.1 * np.sin(2 * np.pi * 7000 * np.arange(5 * SR) / SR).astype("float32")
    band = Preprocessor(SETTINGS, SR)([tone])[0, 100:400].mean(0).argmax().item()
    centres = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 16000 / 700), 130)[1:-1] / 2595) - 1)
    assert abs(centres[band] - 7000) < 200


def test_wrong_length_is_rejected():
    with pytest.raises(ValueError):
        Preprocessor(SETTINGS, SR)([noise()[:-1]])


def test_window_positions():
    assert window_starts(50, 49, 51, 100, 5).tolist() == [47.5]
    assert window_starts(1, 0.5, 1.5, 100, 5).tolist() == [0]
    assert window_starts(99.5, 99, 100, 100, 5).tolist() == [95]
    starts = window_starts(12, 10, 22, 100, 5)
    assert starts[0] == 10 and starts[-1] + 5 == 22 and (np.diff(starts) <= 5).all()


def test_windows_are_read_at_the_right_place(tmp_path):
    samples = np.random.default_rng(0).integers(-9000, 9000, 12 * SR, dtype="int16")
    sf.write(tmp_path / "a.flac", samples, SR, subtype="PCM_16")
    got = read_windows(tmp_path / "a.flac", [2.5, 7.0], 5.0)
    np.testing.assert_array_equal(got[0] * 32768, samples[60000:180000])
    np.testing.assert_array_equal(got[1] * 32768, samples[-120000:])


def test_scores_use_sigmoid_and_top_labels_are_sorted():
    def model(x):
        return SimpleNamespace(logits=torch.tensor([[0.0, 2.0, 1.0]]).repeat(len(x), 1))

    scores = predict_scores(model, torch.zeros(5, 2), 2)
    assert scores.shape == (5, 3) and scores[0, 0] == 0.5 and scores[0].sum() > 1.5
    assert [name for name, _ in top_labels(scores[0], ["a", "b", "c"], 2)] == ["b", "c"]
