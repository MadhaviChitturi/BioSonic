import copy

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from biosonic.data import load_config
from biosonic.detect import (chunk_features, count_windows, event_metrics, iter_window_features,
                             match_events, merge_windows, window_table)
from biosonic.features import clip_to_pcen

SR = 24000
CONFIG = load_config()
BLOCKS = pd.DataFrame({"start_seconds": [0.0, 10.0, 20.0], "end_seconds": [10.0, 20.0, 30.0],
                       "split": ["train", "val", "test"]})


def windows(probabilities):
    return window_table(np.array(probabilities, dtype=float), BLOCKS, CONFIG)


@pytest.mark.parametrize("samples,expected", [(SR - 1, 0), (SR, 1), (SR * 3 // 2 - 1, 1),
                                              (SR * 3 // 2, 2), (10 * SR, 19)])
def test_only_whole_windows_are_counted(samples, expected):
    assert count_windows(samples, CONFIG) == expected


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    samples = np.random.default_rng(3).integers(-900, 900, int(7.3 * SR), dtype="int16")
    path = tmp_path_factory.mktemp("audio") / "noise.flac"
    sf.write(path, samples, SR, subtype="PCM_16")
    samples = samples.astype("float32") / 32768
    count = count_windows(len(samples), CONFIG)
    return path, np.stack([clip_to_pcen(samples[i * SR // 2:i * SR // 2 + SR], CONFIG)
                           for i in range(count)])


@pytest.mark.parametrize("size", [1, 4, 5, 13, 50])
def test_chunk_edges_change_nothing(recording, size):
    path, expected = recording
    parts = [chunk_features(path, first, min(size, len(expected) - first), CONFIG)
             for first in range(0, len(expected), size)]
    np.testing.assert_array_equal(np.concatenate(parts), expected)


def test_worker_processes_return_every_window_in_order(recording):
    path, expected = recording
    config = copy.deepcopy(CONFIG)
    config["inference"].update(windows_per_chunk=3, workers=2)
    got = list(iter_window_features(path, len(expected), config))
    assert [first for first, _ in got] == list(range(0, len(expected), 3))
    np.testing.assert_array_equal(np.concatenate([f for _, f in got]), expected)


def test_window_times_and_splits():
    table = windows([0.1] * 40)
    assert table.loc[3, ["start_seconds", "end_seconds", "centre_seconds"]].tolist() == [1.5, 2.5, 2]
    # Window 19 is centred at exactly 10 s, where the second block starts.
    assert table.split[18] == "train" and table.split[19] == "val"


def test_merging_overlapping_touching_and_separate_windows():
    # Windows 0 and 1 overlap, 3 touches the end of 1, 6 starts 0.5 s after 3 ends.
    hits, merged = merge_windows(windows([0.5, 0.9, 0.4, 0.7, 0.1, 0.1, 0.6]), 0.5, 0.0)
    assert hits.candidate_id.tolist() == ["unit01_c00001"] * 3 + ["unit01_c00002"]
    first = merged.iloc[0]
    assert (first.start_seconds, first.end_seconds, first.duration_seconds) == (0, 2.5, 2.5)
    assert (first.max_probability, first.peak_seconds, first.window_count) == (0.9, 1.0, 3)
    assert first.mean_probability == pytest.approx(0.7)
    assert len(merge_windows(windows([0.5, 0.9, 0.4, 0.7, 0.1, 0.1, 0.6]), 0.5, 0.5)[1]) == 1


def test_split_of_an_interval_follows_its_peak():
    p = np.zeros(40)
    p[17:21] = 0.6, 0.7, 0.8, 0.6
    assert merge_windows(windows(p), 0.5, 0.0)[1].split.tolist() == ["val"]


def test_no_hits_gives_empty_tables():
    hits, merged = merge_windows(windows([0.1, 0.2]), 0.5, 0.0)
    assert len(hits) == len(merged) == 0
    assert event_metrics(merged, [1.0], BLOCKS, [0.5]).recall.max() == 0


def test_matching_is_one_to_one_and_includes_the_limit():
    assert match_events([1.0, 1.2], [1.1], 0.5).tolist() == [0, -1]
    assert match_events([1.0], [0.9, 1.1], 0.5).tolist() == [0]
    assert match_events([1.0, 5.0], [1.5, 5.51], 0.5).tolist() == [0, -1]
    # A nearest-first rule would pair 1.4 with 1.5 and lose one match.
    assert match_events([1.4, 1.9], [1.0, 1.5], 0.5).tolist() == [0, 1]
    assert match_events([], [1.0], 0.5).tolist() == []


def test_matching_finds_the_most_pairs_possible():
    from scipy.sparse import csr_array
    from scipy.sparse.csgraph import maximum_bipartite_matching

    rng = np.random.default_rng(5)
    for _ in range(50):
        peaks, calls = np.sort(rng.uniform(0, 20, 25)), np.sort(rng.uniform(0, 20, 30))
        close = np.abs(peaks[:, None] - calls) <= 0.5
        best = (maximum_bipartite_matching(csr_array(close), perm_type="column") >= 0).sum()
        matched = match_events(peaks, calls, 0.5)
        pairs = matched[matched >= 0]
        assert len(pairs) == best and len(set(pairs)) == len(pairs)
        assert (np.abs(peaks[matched >= 0] - calls[pairs]) <= 0.5).all()


def test_event_metrics_match_a_hand_count():
    intervals = pd.DataFrame({"start_seconds": [1.0, 5.0, 12.0], "end_seconds": [4.0, 6.0, 13.0],
                              "peak_seconds": [1.5, 5.5, 12.5], "split": ["train", "train", "val"]})
    # Two calls in the first interval, none in the second, a missed call at 8 s.
    result = event_metrics(intervals, [1.6, 3.5, 8.0, 12.4], BLOCKS, [0.5]).set_index("split")
    train = result.loc["train"]
    assert (train.matched, train.false_alarms, train.annotated_calls) == (1, 1, 3)
    assert train.precision == 0.5 and train.recall == pytest.approx(1 / 3)
    assert train.share_of_calls_inside_an_interval == pytest.approx(2 / 3)
    assert train.false_alarms_per_hour == pytest.approx(360)
    assert result.loc["val", "f1"] == 1 and result.loc["test", "intervals"] == 0
    assert result.loc["all", "matched"] == 2
