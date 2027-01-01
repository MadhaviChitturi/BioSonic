import numpy as np
import pytest
import soundfile as sf

from biosonic.data import iter_audio, load_annotations, read_audio

SR = 24000


@pytest.fixture
def recording(tmp_path):
    """A 5.5 s FLAC of noise, so any misplaced sample is detectable."""
    samples = np.random.default_rng(42).integers(-20000, 20000, int(5.5 * SR), dtype="int16")
    path = tmp_path / "noise.flac"
    sf.write(path, samples, SR, subtype="PCM_16")
    return path, samples.astype("float32") / 32768


def test_read_audio_returns_exact_range(recording):
    path, expected = recording
    samples, sr = read_audio(path, 1.25, 2.0)
    assert sr == SR and samples.dtype == np.float32
    np.testing.assert_array_equal(samples, expected[30000:78000])


def test_read_audio_reaches_both_ends(recording):
    path, expected = recording
    np.testing.assert_array_equal(read_audio(path, 0, 1)[0], expected[:SR])
    np.testing.assert_array_equal(read_audio(path, 4.5, 1)[0], expected[-SR:])


@pytest.mark.parametrize("start,duration", [(-0.1, 1), (5, 1), (6, 1), (1, 0)])
def test_read_audio_rejects_ranges_outside_recording(recording, start, duration):
    with pytest.raises(ValueError):
        read_audio(recording[0], start, duration)


@pytest.mark.parametrize("chunk_seconds", [0.7, 1.0, 5.5, 60.0])
def test_chunks_cover_every_sample_once(recording, chunk_seconds):
    path, expected = recording
    chunks = list(iter_audio(path, chunk_seconds))
    np.testing.assert_array_equal(np.concatenate([c for _, c in chunks]), expected)
    position = 0
    for start, chunk in chunks:
        assert start == pytest.approx(position / SR)
        position += len(chunk)


def test_stereo_is_averaged_to_mono(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.tile([0.5, 0.0], (SR, 1)), SR, subtype="FLOAT")
    np.testing.assert_allclose(read_audio(path, 0, 1)[0], 0.25)


def test_annotations_tolerate_spaces(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text(" Time (s) , Freq (Hz) \n  445.497, 4779\n 448.256 , 4727 \n")
    table = load_annotations(path)
    assert list(table.columns) == ["time_s", "freq_hz"]
    assert table.values.tolist() == [[445.497, 4779], [448.256, 4727]]


def test_bad_annotation_values_are_kept_as_nan(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("Time (s),Freq (Hz)\n1.0,\noops,4000\n")
    table = load_annotations(path)
    assert len(table) == 2
    assert table.isna().sum().tolist() == [1, 1]


def test_wrong_columns_are_rejected(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("Time (s),Pitch\n1.0,2\n")
    with pytest.raises(ValueError, match="Freq"):
        load_annotations(path)
