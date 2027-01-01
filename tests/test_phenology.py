import pandas as pd

from biosonic.phenology import activity_level, bin_table, local_time, training_share


def test_short_last_bin_and_nothing_lost():
    table = bin_table([0, 599.9, 600, 900], [10, 899], 900, 600)
    assert table.length_seconds.tolist() == [600, 300]
    assert table.candidates.tolist() == [2, 2] and table.annotated_calls.tolist() == [1, 1]
    assert table.candidates_per_hour.tolist() == [12, 24]


def test_levels_use_rates():
    assert activity_level([1, 6, 5], [600, 600, 300], 1.5, 0.5).tolist() == ["low", "typical", "high"]


def test_training_share_and_local_time():
    blocks = pd.DataFrame({"start_seconds": [0, 600], "end_seconds": [600, 1200],
                           "split": ["train", "test"]})
    table = bin_table([], [], 1200, 800)
    assert training_share(table, blocks).tolist() == [0.75, 0]
    assert local_time([0, 3600], "19:31:02") == ["19:31", "20:31"]
