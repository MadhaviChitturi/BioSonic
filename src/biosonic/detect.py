"""Sliding-window detection, merging into candidate intervals, and event matching.

Window positions are whole sample numbers. Window i always starts at i * hop, so
the chunk size cannot change, lose or repeat a window.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf

from biosonic.features import clip_to_pcen


def window_layout(config):
    """Window length and hop in samples."""
    sr = config["audio"]["sample_rate"]
    return round(config["audio"]["clip_seconds"] * sr), round(config["inference"]["hop_seconds"] * sr)


def count_windows(samples, config):
    """Number of whole windows that fit in a recording."""
    length, hop = window_layout(config)
    return max(0, (samples - length) // hop + 1)


def chunk_features(path, first, count, config):
    """PCEN features of windows first to first + count - 1, reading only their audio."""
    length, hop = window_layout(config)
    with sf.SoundFile(str(path)) as f:
        if (f.samplerate, f.channels) != (config["audio"]["sample_rate"], 1):
            raise ValueError("The recording does not match the sample rate or channels in the config")
        f.seek(first * hop)
        samples = f.read((count - 1) * hop + length, dtype="float32")
    return np.stack([clip_to_pcen(samples[i * hop:i * hop + length], config) for i in range(count)])


def iter_window_features(path, total, config):
    """Yield (first window, features) in order, with few chunks in memory at once."""
    size, workers = config["inference"]["windows_per_chunk"], config["inference"]["workers"]
    waiting = deque()
    with ProcessPoolExecutor(workers) as pool:
        for first in range(0, total, size):
            waiting.append((first, pool.submit(
                chunk_features, path, first, min(size, total - first), config)))
            if len(waiting) > workers:
                first, job = waiting.popleft()
                yield first, job.result()
        while waiting:
            first, job = waiting.popleft()
            yield first, job.result()


def split_at(times, blocks):
    """Split of the time block that holds each time."""
    rows = np.searchsorted(blocks.start_seconds.to_numpy(), times, side="right") - 1
    return blocks.split.to_numpy()[rows]


def window_table(probabilities, blocks, config):
    """One row per window, with the split at the window centre."""
    length, hop = window_layout(config)
    sr = config["audio"]["sample_rate"]
    start = np.arange(len(probabilities)) * hop
    table = pd.DataFrame({"window": np.arange(len(probabilities)), "start_seconds": start / sr,
                          "end_seconds": (start + length) / sr,
                          "centre_seconds": (start + length / 2) / sr,
                          "probability": probabilities})
    table["split"] = split_at(table.centre_seconds, blocks)
    return table


def merge_windows(windows, threshold, max_gap):
    """Return (windows at or above the threshold, merged intervals).

    A window joins the interval before it when it overlaps it, touches it, or
    starts at most max_gap seconds after its end. The mean probability and window
    count cover only windows at or above the threshold. The peak time is the
    centre of the most probable window (the earliest if tied), and it decides the split.
    """
    hits = windows[windows.probability >= threshold].copy()
    gaps = hits.start_seconds.to_numpy()[1:] - hits.end_seconds.to_numpy()[:-1]
    # A new interval starts at the first hit and after every gap that is too long.
    group = np.cumsum(np.r_[True, gaps > max_gap + 1e-9])[: len(hits)] - 1
    hits["candidate_id"] = [f"unit01_c{g + 1:05d}" for g in group]
    grouped = hits.groupby("candidate_id", sort=False)
    merged = grouped.agg(
        start_seconds=("start_seconds", "first"), end_seconds=("end_seconds", "last"),
        max_probability=("probability", "max"), mean_probability=("probability", "mean"),
        window_count=("probability", "size"))
    peak = hits.loc[grouped.probability.idxmax()] if len(hits) else hits
    merged["peak_seconds"], merged["split"] = peak.centre_seconds.to_numpy(), peak.split.to_numpy()
    merged.insert(2, "duration_seconds", merged.end_seconds - merged.start_seconds)
    return hits.reset_index(drop=True), merged.reset_index()


def match_events(peaks, calls, tolerance):
    """Match sorted peaks and calls one-to-one within the tolerance.

    Taking the earliest possible pair each time gives the largest number of
    matches. Returns the index of the matched call for each peak, or -1.
    """
    peaks, calls = np.asarray(peaks), np.asarray(calls)
    if (np.diff(peaks) < 0).any() or (np.diff(calls) < 0).any():
        raise ValueError("Times must be sorted")
    matched, i, j = np.full(len(peaks), -1), 0, 0
    while i < len(peaks) and j < len(calls):
        if abs(peaks[i] - calls[j]) <= tolerance + 1e-9:
            matched[i] = j
            i, j = i + 1, j + 1
        elif peaks[i] < calls[j]:
            i += 1
        else:
            j += 1
    return matched


def calls_inside(intervals, calls):
    """Number of calls inside each interval, and whether each call is inside one."""
    first = np.searchsorted(calls, intervals.start_seconds, side="left")
    last = np.searchsorted(calls, intervals.end_seconds, side="right")
    covered = np.zeros(len(calls), dtype=bool)
    for a, b in zip(first, last):
        covered[a:b] = True
    return last - first, covered


def event_metrics(intervals, calls, blocks, tolerances):
    """Scores per split and tolerance.

    Matching runs over the whole night, so a pair that straddles a block edge is
    still a match. Precision uses intervals in the split, recall uses calls in it.
    """
    calls = np.sort(np.asarray(calls, dtype=float))
    call_split = split_at(calls, blocks)
    held, covered = calls_inside(intervals, calls)
    hours = (blocks.end_seconds - blocks.start_seconds).groupby(blocks.split).sum() / 3600
    rows = []
    for tolerance in tolerances:
        match = match_events(intervals.peak_seconds, calls, tolerance)
        call_matched = np.isin(np.arange(len(calls)), match)
        for split in ("train", "val", "test", "all"):
            mine = (intervals.split == split).to_numpy() | (split == "all")
            theirs = (call_split == split) | (split == "all")
            time = hours.sum() if split == "all" else hours[split]
            precision = (match[mine] >= 0).mean() if mine.any() else 0.0
            recall = call_matched[theirs].mean() if theirs.any() else 0.0
            wrong = mine & (match < 0)
            rows.append({
                "tolerance_seconds": tolerance, "split": split, "hours": time,
                "annotated_calls": int(theirs.sum()), "intervals": int(mine.sum()),
                "matched": int((match[mine] >= 0).sum()),
                "precision": precision, "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                "false_alarms": int(wrong.sum()), "false_alarms_per_hour": wrong.sum() / time,
                "false_alarms_holding_a_call": int((wrong & (held > 0)).sum()),
                "share_of_calls_inside_an_interval": covered[theirs].mean() if theirs.any() else 0.0,
            })
    return pd.DataFrame(rows)
