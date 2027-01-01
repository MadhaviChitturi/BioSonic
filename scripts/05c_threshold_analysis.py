"""Summarise the listening review and compare detection settings on validation blocks.

The test split is never scored here. The likely causes in error_causes.csv were
assigned by looking at spectrograms, not by code.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_annotations, load_config, resolve_path
from biosonic.detect import calls_inside, match_events, merge_windows

GAP_NAMES = {-0.5: "consecutive only", 0.0: "touching", 0.5: "0.5 s gap"}


def summarise_review(folder):
    key = pd.read_csv(folder / "review_key_DO_NOT_OPEN.csv")
    answers = pd.read_csv(folder / "review_answers.csv")
    joined = key.merge(answers, on=["pack_id", "review_id"], how="outer", validate="1:1",
                       indicator=True)
    if (joined._merge != "both").any() or joined.answer.isna().any():
        raise SystemExit("Answers and key do not match, or some clips have no answer")
    joined = joined.drop(columns="_merge").merge(
        pd.read_csv(folder / "error_causes.csv"), on="review_id", how="left", validate="1:1")
    errors = joined[joined.category != "matched"]
    if errors.likely_cause.isna().any():
        raise SystemExit("Some reviewed errors have no likely cause")
    joined.to_csv(folder / "review_joined.csv", index=False)
    by_answer = pd.crosstab(joined.category, joined.answer)
    by_cause = pd.crosstab([errors.category, errors.likely_cause], errors.answer)
    by_answer.to_csv(folder / "review_summary.csv")
    by_cause.to_csv(folder / "review_causes.csv")
    print(by_answer.to_string(), "\n\n", by_cause.to_string(), sep="")


def block_counts(windows, calls, blocks, threshold, gap, minimum, tolerance):
    """Counts per validation block, using the same matching as the event metrics."""
    _, merged = merge_windows(windows, threshold, gap)
    merged = merged[merged.window_count >= minimum]
    match = match_events(merged.peak_seconds, calls, tolerance)
    covered = calls_inside(merged, calls)[1]
    size, count = blocks.end_seconds[0], len(blocks)

    def per_block(times):
        return np.bincount((np.asarray(times) // size).astype(int), minlength=count)

    table = pd.DataFrame({
        "intervals": per_block(merged.peak_seconds),
        "matched_intervals": per_block(merged.peak_seconds[match >= 0]),
        "calls": per_block(calls), "matched_calls": per_block(calls[match[match >= 0]]),
        "calls_inside": per_block(calls[covered]),
        "hours": (blocks.end_seconds - blocks.start_seconds) / 3600})
    return table[blocks.split == "val"]


def scores(total):
    """Scores from summed counts; works on one sum or on arrays of sums."""
    precision = total["matched_intervals"] / np.maximum(total["intervals"], 1)
    recall = total["matched_calls"] / np.maximum(total["calls"], 1)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / np.maximum(precision + recall, 1e-12),
            "false_alarms_per_hour": (total["intervals"] - total["matched_intervals"]) / total["hours"],
            "share_of_calls_inside_an_interval": total["calls_inside"] / np.maximum(total["calls"], 1)}


def plot_sweep(sweep, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, gap in zip(axes, sorted(sweep.merge_gap_seconds.unique())):
        for minimum, style in zip(sorted(sweep.min_windows.unique()), ("-", "--", ":")):
            part = sweep[(sweep.merge_gap_seconds == gap) & (sweep.min_windows == minimum)]
            # Log-odds spacing separates the thresholds close to 1.
            x = np.log(part.threshold / (1 - part.threshold))
            for name, colour in (("precision", "C0"), ("recall", "C1"), ("f1", "C2")):
                ax.plot(x, part[name], style, color=colour, marker="o", ms=2.5,
                        label=f"{name}, at least {minimum} window{'s' if minimum > 1 else ''}")
        ticks = np.array([0.1, 0.5, 0.8, 0.95, 0.99, 0.999])
        ax.set_xticks(np.log(ticks / (1 - ticks)), [str(t) for t in ticks])
        ax.set(title=f"Merging: {GAP_NAMES.get(gap, gap)}", xlabel="Threshold (log-odds spacing)",
               ylim=(0, 1))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Event score, validation, 0.5 s tolerance")
    axes[-1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    config = load_config()
    outputs, settings = resolve_path(config["paths"]["outputs_dir"]), config["threshold_sweep"]
    out = outputs / "review"
    summarise_review(out)

    windows = pd.read_csv(outputs / "detection" / "unit01_window_probabilities.csv")
    blocks = pd.read_csv(outputs / "split_blocks.csv")
    calls = np.sort(load_annotations(resolve_path(config["paths"]["annotations"])).time_s.to_numpy())
    tolerance = config["inference"]["match_tolerances_seconds"][0]
    # Rows of the resample: how often each validation block is drawn.
    val_blocks = int((blocks.split == "val").sum())
    draws = np.random.default_rng(config["seed"]).multinomial(
        val_blocks, np.full(val_blocks, 1 / val_blocks), size=settings["bootstrap_repeats"])
    rows, per_block, resampled = [], [], []
    for threshold in settings["thresholds"]:
        for gap in settings["merge_gaps_seconds"]:
            for minimum in settings["min_windows"]:
                counts = block_counts(windows, calls, blocks, threshold, gap, minimum, tolerance)
                setting = {"threshold": threshold, "merge_gap_seconds": gap, "min_windows": minimum}
                f1 = scores({c: draws @ counts[c].to_numpy() for c in counts})["f1"]
                resampled.append(f1)
                rows.append({**setting, **counts.sum().drop("hours").astype(int),
                             **scores(counts.sum()), "f1_low": np.quantile(f1, 0.025),
                             "f1_high": np.quantile(f1, 0.975)})
                per_block.append(counts.assign(**setting).rename_axis("block").reset_index())
    sweep = pd.DataFrame(rows)
    resampled = np.array(resampled)
    sweep["share_of_resamples_best"] = np.bincount(resampled.argmax(axis=0),
                                                   minlength=len(sweep)) / resampled.shape[1]
    sweep.to_csv(out / "threshold_sweep_val.csv", index=False)
    pd.concat(per_block).to_csv(out / "threshold_sweep_val_blocks.csv", index=False)
    plot_sweep(sweep, out / "threshold_sweep_val.png")
    print("\n" + sweep.sort_values("f1", ascending=False).head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
