"""Choose events for the blind listening review and prepare them for the ear and eye."""

import numpy as np
import pandas as pd

from biosonic.detect import calls_inside, match_events, split_at


def review_pools(intervals, windows, calls, blocks, config):
    """All events of the review split that could be reviewed, by category.

    matched: interval matched to an annotated call. false_positive: interval with
    no annotated call in it or near its peak. missed: annotated call outside every
    interval. Calls that are only unmatched because intervals were merged are left
    out. The probability of a missed call is that of the window centred nearest to it.
    """
    settings, calls = config["review"], np.sort(np.asarray(calls, dtype=float))
    match = match_events(intervals.peak_seconds, calls,
                         config["inference"]["match_tolerances_seconds"][0])
    held, covered = calls_inside(intervals, calls)
    peaks = intervals.peak_seconds.to_numpy()
    nearest = np.abs(peaks[:, None] - calls).min(axis=1)
    centres = windows.centre_seconds.to_numpy()
    closest = np.abs(calls[~covered][:, None] - centres).argmin(axis=1)

    def from_intervals(mask, category):
        rows = intervals[mask]
        return pd.DataFrame({"category": category, "event_seconds": rows.peak_seconds,
                             "probability": rows.max_probability,
                             "candidate_id": rows.candidate_id})

    pool = pd.concat([
        from_intervals(match >= 0, "matched"),
        from_intervals((match < 0) & (held == 0)
                       & (nearest > settings["false_positive_min_distance_seconds"]),
                       "false_positive"),
        pd.DataFrame({"category": "missed", "event_seconds": calls[~covered],
                      "probability": windows.probability.to_numpy()[closest], "candidate_id": ""}),
    ], ignore_index=True)
    half = settings["clip_seconds"] / 2
    fits = pool.event_seconds.between(half, blocks.end_seconds.max() - half)
    return pool[fits & (split_at(pool.event_seconds, blocks) == settings["split"])]


def spread_sample(pool, count, time_groups, rng):
    """Random events spread over time, and over probability within each part of the night."""
    if len(pool) <= count:
        return pool
    per_group = [len(part) for part in np.array_split(np.arange(count), time_groups)]
    chosen = []
    by_time = pool.sort_values("event_seconds")
    for rows, wanted in zip(np.array_split(np.arange(len(pool)), time_groups), per_group):
        group = by_time.iloc[rows].sort_values("probability")
        for part in np.array_split(np.arange(len(group)), wanted):
            chosen.append(group.index[rng.choice(part)])
    return pool.loc[chosen]


def choose_review_clips(pool, config):
    """Shuffled key table. The review number says nothing about the category."""
    settings, rng = config["review"], np.random.default_rng(config["seed"])
    picked = pd.concat([
        spread_sample(pool[pool.category == name], settings["clips_per_category"],
                      settings["time_groups"], rng)
        for name in ("matched", "false_positive", "missed")])
    key = picked.iloc[rng.permutation(len(picked))].reset_index(drop=True)
    key.insert(0, "review_id", [f"clip_{i + 1:02d}" for i in range(len(key))])
    return key


def normalise_volume(samples, peak_level):
    """Remove any constant offset and scale the loudest sample to peak_level."""
    samples = samples - samples.mean()
    peak = np.abs(samples).max()
    return samples * (peak_level / peak) if peak > 0 else samples
