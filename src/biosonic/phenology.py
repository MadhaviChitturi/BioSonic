"""Candidate call activity through the night, in fixed time bins."""

import numpy as np
import pandas as pd


def bin_table(peaks, calls, duration, width):
    """Counts and calls per hour in bins of `width` seconds. The last bin may be shorter,
    so compare bins by their per-hour rate, not their count."""
    starts = np.arange(0, duration, width, dtype=float)
    ends = np.minimum(starts + width, duration)
    edges = np.r_[starts, duration]
    table = pd.DataFrame({"start_seconds": starts, "end_seconds": ends,
                          "length_seconds": ends - starts,
                          "candidates": np.histogram(peaks, edges)[0],
                          "annotated_calls": np.histogram(calls, edges)[0]})
    table["candidates_per_hour"] = table.candidates * 3600 / table.length_seconds
    table["annotated_per_hour"] = table.annotated_calls * 3600 / table.length_seconds
    table["candidates_per_annotated_call"] = table.candidates / table.annotated_calls.where(
        table.annotated_calls > 0)
    return table


def activity_level(counts, lengths, high, low):
    """"high" or "low" when a bin's rate is at least `high` times, or at most `low` times,
    the rate over the whole night; otherwise "typical"."""
    counts, lengths = np.asarray(counts, float), np.asarray(lengths, float)
    ratio = (counts / lengths) / (counts.sum() / lengths.sum())
    return np.where(ratio >= high, "high", np.where(ratio <= low, "low", "typical"))


def training_share(table, blocks):
    """Share of each bin's time that lies in training blocks."""
    train = blocks[blocks.split == "train"]
    return np.array([np.clip(np.minimum(train.end_seconds, b) - np.maximum(train.start_seconds, a),
                             0, None).sum() / (b - a)
                     for a, b in zip(table.start_seconds, table.end_seconds)])


def local_time(seconds, start):
    """Estimated clock time "HH:MM" for elapsed seconds, from a start given as "HH:MM:SS"."""
    base = pd.Timestamp(f"2000-01-01 {start}")
    return [(base + pd.Timedelta(seconds=float(s))).strftime("%H:%M") for s in seconds]
