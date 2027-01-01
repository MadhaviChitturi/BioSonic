import copy

import numpy as np
import pandas as pd
import pytest

from biosonic.data import load_config
from biosonic.review import choose_review_clips, normalise_volume, review_pools, spread_sample

CONFIG = load_config()
BLOCKS = pd.DataFrame({"start_seconds": [0.0, 100.0], "end_seconds": [100.0, 200.0],
                       "split": ["train", "val"]})


def test_pools_use_the_right_events():
    starts = np.array([10.0, 110, 120, 130, 140, 198.5])
    intervals = pd.DataFrame({"candidate_id": list("abcdef"), "start_seconds": starts,
                              "end_seconds": starts + [1, 1, 3, 1, 1, 1],
                              "peak_seconds": starts + 0.5, "max_probability": 0.9})
    windows = pd.DataFrame({"centre_seconds": np.arange(0.5, 200, 0.5)})
    windows["probability"] = windows.centre_seconds / 1000
    # a: train. b: matched. c: matched, and a second call inside is not "missed".
    # d: annotated call too near. e: false positive. f: too close to the end. 170.1: missed.
    calls = [10.5, 110.5, 120.5, 122.5, 131.9, 170.1]
    pool = review_pools(intervals, windows, calls, BLOCKS, CONFIG)
    groups = pool.groupby("category").event_seconds.apply(list)
    assert groups["matched"] == [110.5, 120.5]
    assert groups["false_positive"] == [140.5]
    assert groups["missed"] == [131.9, 170.1]
    assert pool.probability[pool.event_seconds == 170.1].item() == pytest.approx(0.17)


@pytest.fixture
def pool():
    rng = np.random.default_rng(1)
    return pd.DataFrame({"category": np.repeat(["matched", "false_positive", "missed"], [90, 300, 22]),
                         "event_seconds": rng.uniform(0, 1000, 412),
                         "probability": rng.uniform(0, 1, 412), "candidate_id": ""})


def test_choice_is_balanced_unique_and_repeatable(pool):
    key = choose_review_clips(pool, CONFIG)
    assert key.category.value_counts().to_dict() == {"matched": 20, "false_positive": 20, "missed": 20}
    assert key.review_id.is_unique and key.event_seconds.is_unique
    pd.testing.assert_frame_equal(key, choose_review_clips(pool, CONFIG))
    other = copy.deepcopy(CONFIG)
    other["seed"] = 7
    assert not key.equals(choose_review_clips(pool, other))
    # Shuffled: no long run of one category.
    assert (key.category != key.category.shift()).sum() > 20


def test_sample_covers_time_and_probability(pool):
    big = pool[pool.category == "false_positive"]
    chosen = spread_sample(big, 20, 5, np.random.default_rng(0))
    edges = big.event_seconds.quantile([0.2, 0.4, 0.6, 0.8])
    assert np.bincount(np.searchsorted(edges, chosen.event_seconds)).tolist() == [4] * 5
    assert chosen.probability.min() < 0.25 and chosen.probability.max() > 0.75


def test_small_pool_is_used_whole(pool):
    assert len(spread_sample(pool.head(7), 20, 5, np.random.default_rng(0))) == 7


def test_volume_is_normalised():
    samples = 0.1 + 0.01 * np.sin(np.arange(1000))
    result = normalise_volume(samples, 0.9)
    assert np.abs(result).max() == pytest.approx(0.9) and abs(result.mean()) < 1e-6
    assert (normalise_volume(np.zeros(10), 0.9) == 0).all()
