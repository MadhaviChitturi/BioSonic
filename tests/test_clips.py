import copy

import numpy as np
import pandas as pd
import pytest

from biosonic.clips import SPLITS, choose_clips, make_blocks, share_out
from biosonic.data import load_annotations, load_config, read_audio, resolve_path
from biosonic.features import clip_to_pcen

SR = 24000
CONFIG = load_config()
DURATION = 4 * 3600


def check_rules(clips, calls, blocks):
    """The rules every clip table must obey."""
    background = clips[clips.label == 0].centre_seconds.to_numpy()
    calls = np.sort(calls)
    assert np.abs(background[:, None] - calls).min() >= 2.0
    assert np.diff(np.sort(clips[clips.label == 0].centre_sample)).min() >= SR
    assert blocks.block.is_unique and set(blocks.split) == set(SPLITS)
    assert (clips.groupby("block").split.nunique() == 1).all()
    assert (clips.split.to_numpy() == blocks.split.to_numpy()[clips.block]).all()
    assert (clips.block == clips.centre_seconds // 600).all()
    changes = blocks.start_seconds.to_numpy()[1:][
        blocks.split.to_numpy()[1:] != blocks.split.to_numpy()[:-1]]
    assert np.abs(clips.centre_seconds.to_numpy()[:, None] - changes).min() >= 2.0
    assert clips.clip_id.is_unique


@pytest.fixture(scope="module")
def made_up():
    """Four hours with calls at both ends and one very busy stretch."""
    rng = np.random.default_rng(1)
    calls = np.sort(np.r_[0.2, DURATION - 0.2, rng.uniform(0, DURATION, 500),
                          rng.uniform(13200, 13800, 500)])
    settings = dict(CONFIG["split"], candidates=2000)
    config = copy.deepcopy(CONFIG)
    blocks = make_blocks(calls, DURATION, settings, 42)
    clips, report = choose_clips(calls, blocks, DURATION * SR, config)
    return calls, blocks, clips, report


def test_rules_hold_on_made_up_data(made_up):
    calls, blocks, clips, _ = made_up
    check_rules(clips, calls, blocks)


def test_calls_too_close_to_the_ends_are_counted(made_up):
    calls, _, clips, report = made_up
    assert report["positives_skipped_outside_recording"] == 2
    used = (clips.label == 1).sum()
    assert used + 2 + report["positives_skipped_near_split_boundary"] == len(calls)


def test_busy_block_shortage_is_reported_and_replaced(made_up):
    _, _, clips, report = made_up
    assert 22 in [b["block"] for b in report["blocks_short_of_background"]]
    assert report["background_made"] == report["background_wanted"] == (clips.label == 0).sum()


def test_very_busy_block_stays_in_train(made_up):
    assert made_up[1].split[22] == "train"


def test_choice_is_repeatable(made_up):
    calls, blocks, clips, _ = made_up
    again = make_blocks(calls, DURATION, dict(CONFIG["split"], candidates=2000), 42)
    pd.testing.assert_frame_equal(blocks, again)
    pd.testing.assert_frame_equal(clips, choose_clips(calls, again, DURATION * SR, CONFIG)[0])


def test_share_out_respects_capacity_and_total():
    taken = share_out(np.array([5, 1, 0]), np.array([2, 9, 9]), 6)
    assert taken.tolist() == [2, 2, 2]
    assert share_out(np.array([5, 5]), np.array([1, 2]), 10).tolist() == [1, 2]


# Checks on the dataset built by scripts/02_build_clips.py

PROCESSED = resolve_path(CONFIG["paths"]["processed_dir"])
AUDIO = resolve_path(CONFIG["paths"]["audio"])
needs_data = pytest.mark.skipif(
    not (PROCESSED / "unit01_clips.csv").exists() or not AUDIO.exists(),
    reason="run scripts/02_build_clips.py first",
)


@pytest.fixture(scope="module")
def built():
    clips = pd.read_csv(PROCESSED / "unit01_clips.csv")
    features = np.load(PROCESSED / "unit01_X_pcen.npy", mmap_mode="r")
    labels = np.load(PROCESSED / "unit01_y_labels.npy")
    return clips, features, labels


@needs_data
def test_built_dataset_obeys_the_rules(built):
    calls = load_annotations(resolve_path(CONFIG["paths"]["annotations"])).time_s.to_numpy()
    blocks = pd.read_csv(resolve_path(CONFIG["paths"]["outputs_dir"]) / "split_blocks.csv")
    check_rules(built[0], calls, blocks)
    positive = built[0][built[0].label == 1].centre_seconds.to_numpy()
    assert np.isin(np.rint(positive * 1000), np.rint(calls * 1000)).all()


@needs_data
def test_built_features_are_complete(built):
    clips, features, labels = built
    assert features.shape == (len(clips), 128, 94) and features.dtype == np.float32
    assert all(np.isfinite(features[i:i + 500]).all() for i in range(0, len(features), 500))
    np.testing.assert_array_equal(labels, clips.label)


@needs_data
def test_saved_features_match_the_audio(built):
    clips, features, _ = built
    for i in np.random.default_rng(0).choice(len(clips), 40, replace=False):
        samples, _ = read_audio(AUDIO, clips.centre_seconds[i] - 0.5, 1.0)
        np.testing.assert_array_equal(features[i], clip_to_pcen(samples, CONFIG))
