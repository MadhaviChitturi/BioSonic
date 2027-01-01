"""Choose clip centres and assign time blocks to train, validation and test.

Centres are whole sample numbers, so spacing rules hold exactly.
"""

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def make_blocks(call_times, duration, settings, seed):
    """Assign whole blocks of the recording to the splits.

    Many random assignments are compared. The best one is closest to the target
    share of calls, of recording time in each quarter of the night, and of busy
    and quiet blocks. Blocks holding a large part of the calls stay in train, so
    validation and test scores never depend mainly on one block.
    """
    size = settings["block_seconds"]
    count = int(np.ceil(duration / size))
    blocks = pd.DataFrame({"block": np.arange(count)})
    blocks["start_seconds"] = blocks.block * float(size)
    blocks["end_seconds"] = np.minimum(blocks.start_seconds + size, duration)
    calls = np.bincount((np.asarray(call_times) // size).astype(int), minlength=count)
    blocks["annotated_calls"] = calls
    quarter = blocks.block.to_numpy() * 4 // count
    # Busy means above the median of its own quarter of the night.
    busy = calls > blocks.groupby(quarter).annotated_calls.transform("median").to_numpy()
    blocks["quarter"], blocks["busy"] = quarter + 1, busy

    shares = np.array([settings["shares"][s] for s in SPLITS])
    limit = settings["max_block_share"] * shares[1:].min() * calls.sum()
    movable = np.flatnonzero(calls <= limit)
    # Columns to balance: calls, then blocks in each quarter and activity level.
    groups = [calls / calls.sum()]
    for q in range(4):
        for level in (False, True):
            member = (quarter == q) & (busy == level)
            groups.append(member / max(member.sum(), 1))
    groups = np.array(groups).T
    weights = np.array([200.0] + [1.0] * 8)  # the call shares matter most

    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    for _ in range(settings["candidates"]):
        labels = np.zeros(count, dtype=int)
        sizes = rng.integers(max(1, count // 12), count // 5 + 2, size=2)
        chosen = rng.permutation(movable)[: sizes.sum()]
        labels[chosen[: sizes[0]]], labels[chosen[sizes[0]:]] = 1, 2
        got = np.array([groups[labels == s].sum(axis=0) for s in range(3)])
        score = (weights * (got - shares[:, None]) ** 2).sum()
        if score < best_score:
            best, best_score = labels, score
    blocks["split"] = np.array(SPLITS)[best]
    return blocks


def distance_to_other_split(centres, sr, blocks):
    """Seconds from each centre to the nearest edge shared with another split."""
    split = blocks.split.to_numpy()
    edges = blocks.start_seconds.to_numpy()[1:][split[1:] != split[:-1]]
    if not len(edges):
        return np.full(len(centres), np.inf)
    return np.abs(np.asarray(centres)[:, None] / sr - edges).min(axis=1)


def background_slots(call_centres, total_samples, clip_samples, min_distance, rng):
    """Centres that obey the distance rule and are at least one clip apart."""
    calls = np.unique(call_centres)
    low = np.r_[clip_samples // 2, calls + min_distance]
    high = np.r_[calls - min_distance, total_samples - (clip_samples - clip_samples // 2)]
    slots, earliest = [], 0
    for a, b in zip(low, high):
        a = max(a, earliest)
        if b < a:
            continue
        # A random start avoids always sampling exactly at the minimum distance.
        a += rng.integers(0, (b - a) % clip_samples + 1)
        found = np.arange(a, b + 1, clip_samples)
        slots.append(found)
        earliest = found[-1] + clip_samples
    return np.concatenate(slots) if slots else np.array([], dtype=int)


def share_out(wanted, capacity, total):
    """Give each block what it wants up to capacity, then spread any shortfall evenly."""
    taken = np.minimum(wanted, capacity)
    left = min(total, capacity.sum()) - taken.sum()
    while left > 0:
        open_blocks = np.flatnonzero(taken < capacity)
        open_blocks = open_blocks[np.argsort(taken[open_blocks], kind="stable")][:left]
        taken[open_blocks] += 1
        left -= len(open_blocks)
    return taken


def choose_clips(call_times, blocks, total_samples, config):
    """Return (clip table sorted by time, counts of what was skipped)."""
    sr = config["audio"]["sample_rate"]
    clip = round(config["audio"]["clip_seconds"] * sr)
    guard = config["split"]["boundary_guard_seconds"]
    size = round(config["split"]["block_seconds"] * sr)
    settings = config["clips"]
    rng = np.random.default_rng(config["seed"])
    split = blocks.split.to_numpy()

    calls = np.rint(np.asarray(call_times) * sr).astype(int)
    inside = (calls - clip // 2 >= 0) & (calls - clip // 2 + clip <= total_samples)
    clear = distance_to_other_split(calls, sr, blocks) >= guard
    positive = calls[inside & clear]

    # One extra sample keeps the rule true for the unrounded annotation times.
    distance = int(np.ceil(settings["background_min_distance_seconds"] * sr)) + 1
    slots = background_slots(calls, total_samples, clip, distance, rng)
    slots = slots[distance_to_other_split(slots, sr, blocks) >= guard]
    slot_block = slots // size
    capacity = np.bincount(slot_block, minlength=len(blocks))
    wanted = np.rint(np.bincount(positive // size, minlength=len(blocks))
                     * settings["background_ratio"]).astype(int)
    taken = np.zeros(len(blocks), dtype=int)
    for name in SPLITS:
        m = split == name
        taken[m] = share_out(wanted[m], capacity[m], wanted[m].sum())
    background = np.concatenate([
        rng.choice(slots[slot_block == b], n, replace=False) for b, n in enumerate(taken) if n
    ])

    table = pd.DataFrame({
        "centre_sample": np.r_[positive, background],
        "label": np.r_[np.ones(len(positive), int), np.zeros(len(background), int)],
    }).sort_values(["centre_sample", "label"], ignore_index=True)
    table.insert(0, "clip_id", [f"unit01_{i:05d}" for i in range(len(table))])
    table["centre_seconds"] = table.centre_sample / sr
    table["block"] = table.centre_sample // size
    table["split"] = split[table.block]
    report = {
        "annotated_calls": len(calls),
        "positives_skipped_outside_recording": int((~inside).sum()),
        "positives_skipped_near_split_boundary": int((inside & ~clear).sum()),
        "background_wanted": int(wanted.sum()),
        "background_made": int(taken.sum()),
        "blocks_short_of_background": [
            {"block": int(b), "wanted": int(wanted[b]), "available": int(capacity[b])}
            for b in np.flatnonzero(capacity < wanted)
        ],
    }
    return table, report
