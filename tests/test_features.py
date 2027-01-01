import numpy as np
import pytest
import soundfile as sf

from biosonic.data import iter_audio, load_config, read_audio
from biosonic.features import clip_to_pcen

SR = 24000
CONFIG = load_config()


def noise(seconds, seed=42, level=0.02):
    return np.random.default_rng(seed).normal(0, level, int(seconds * SR)).astype("float32")


def test_shape_type_and_finite():
    feature = clip_to_pcen(noise(1), CONFIG)
    assert feature.shape == (128, 94)
    assert feature.dtype == np.float32
    assert np.isfinite(feature).all()


def test_silence_is_finite():
    assert np.isfinite(clip_to_pcen(np.zeros(SR, "float32"), CONFIG)).all()


@pytest.mark.parametrize("samples", [noise(0.5), noise(2), np.zeros((SR, 2), "float32")])
def test_wrong_clip_length_or_channels_is_rejected(samples):
    with pytest.raises(ValueError):
        clip_to_pcen(samples, CONFIG)


def test_no_startup_band():
    """Steady noise should look the same at the start of a clip as later on."""
    feature = np.mean([clip_to_pcen(noise(1, seed), CONFIG) for seed in range(10)], axis=0)
    # The first two frames are partly zero padding, so they are not compared.
    assert feature[:, 2:12].mean() == pytest.approx(feature[:, 40:].mean(), rel=0.1)


def test_call_stands_out():
    samples = noise(1)
    t = np.arange(int(0.05 * SR)) / SR
    samples[SR // 2 : SR // 2 + len(t)] += 0.03 * np.sin(2 * np.pi * 7000 * t).astype("float32")
    feature = clip_to_pcen(samples, CONFIG)
    frame = np.unravel_index(feature.argmax(), feature.shape)[1]
    assert 0.48 <= frame * 256 / SR <= 0.57


def test_same_clip_read_in_different_ways_gives_identical_features(tmp_path):
    path = tmp_path / "noise.flac"
    sf.write(path, noise(10), SR, subtype="PCM_16")
    first = clip_to_pcen(read_audio(path, 6.5, 1.0)[0], CONFIG)
    read_audio(path, 0.3, 2.0)
    again = clip_to_pcen(read_audio(path, 6.5, 1.0)[0], CONFIG)
    from_chunks = np.concatenate([c for _, c in iter_audio(path, 0.7)])[int(6.5 * SR):int(7.5 * SR)]
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first, clip_to_pcen(from_chunks, CONFIG))
