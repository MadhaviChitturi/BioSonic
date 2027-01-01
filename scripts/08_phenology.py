"""Phase 8: how candidate call activity changes through the night."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_annotations, load_config, resolve_path
from biosonic.detect import calls_inside, merge_windows
from biosonic.phenology import activity_level, bin_table, local_time, training_share

BLUE, GREY, SHADE = "#1f77b4", "#444444", "#f2d8a7"


def shade_training(axis, blocks):
    for number, block in enumerate(blocks[blocks.split == "train"].itertuples()):
        axis.axvspan(block.start_seconds / 3600, block.end_seconds / 3600, color=SHADE, alpha=0.5,
                     lw=0, label=None if number else "used for training")


def steps(axis, table, column, **style):
    edges = np.r_[table.start_seconds, table.end_seconds.iloc[-1]] / 3600
    axis.stairs(table[column], edges, **style)


def save(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main():
    config = load_config()
    paths, settings = config["paths"], config["phenology"]
    outputs = resolve_path(paths["outputs_dir"])
    out = outputs / "phenology"
    out.mkdir(parents=True, exist_ok=True)
    rate = config["audio"]["sample_rate"]
    source = json.loads((outputs / "detection" / "window_source.json").read_text(encoding="utf-8"))
    duration = source["recording_frames"] / rate
    calls = load_annotations(resolve_path(paths["annotations"])).time_s.to_numpy()
    windows = pd.read_csv(outputs / "detection" / "unit01_window_probabilities.csv")
    blocks = pd.read_csv(outputs / "split_blocks.csv")
    chosen, gap = config["inference"]["threshold"], config["inference"]["merge_gap_seconds"]
    peaks = pd.read_csv(outputs / "detection" / "unit01_merged_candidate_intervals.csv").peak_seconds
    high, low = settings["high_ratio"], settings["low_ratio"]
    widths, main_width = settings["bin_minutes"], settings["main_bin_minutes"]

    # 1-4: counts per bin, with annotated calls and training time
    tables = {}
    for minutes in widths:
        table = bin_table(peaks, calls, duration, 60 * minutes)
        table.insert(2, "estimated_local_start",
                     local_time(table.start_seconds, settings["local_start"]))
        table["training_share"] = training_share(table, blocks)
        for column, name in (("candidates", "candidate_level"), ("annotated_calls", "annotated_level")):
            table[name] = activity_level(table[column], table.length_seconds, high, low)
        table.to_csv(out / f"activity_{minutes}min.csv", index=False, float_format="%.6g")
        tables[minutes] = table
    figure, axes = plt.subplots(len(widths), 1, figsize=(13, 10), sharex=True)
    for axis, minutes in zip(axes, widths):
        shade_training(axis, blocks)
        steps(axis, tables[minutes], "annotated_per_hour", color=GREY, label="annotated calls")
        steps(axis, tables[minutes], "candidates_per_hour", color=BLUE, label="candidate calls")
        axis.set(ylabel="calls per hour", title=f"{minutes}-minute bins")
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("elapsed recording time (hours)")
    top = axes[0].secondary_xaxis("top", functions=(lambda h: h, lambda h: h))
    ticks = np.arange(0, duration / 3600, 1)
    top.set_xticks(ticks, local_time(ticks * 3600, settings["local_start"]))
    top.set_xlabel("estimated local time (start time corrected by 4 hours)")
    save(figure, out / "activity.png")

    hourly = bin_table(peaks, calls, duration, 3600)
    hourly.to_csv(out / "activity_hourly.csv", index=False, float_format="%.6g")

    # 5: predicted groups and species
    predicted = pd.read_csv(outputs / "classification" / "regional_predictions.csv")
    share = float((predicted.group == "uncertain").mean())
    title = f"Predicted, unverified. Uncertain: {share:.1%} of {len(predicted)} candidates"
    width = 60 * settings["species_bin_minutes"]
    edges = np.r_[np.arange(0, duration, width), duration]
    names = predicted.predicted_name[predicted.predicted_name != "uncertain"].value_counts()
    picked = {"group": ["thrush", "warbler", "sparrow", "other"],
              "predicted_name": names.head(settings["top_species"]).index.tolist()}
    for column, values in picked.items():
        counts = pd.DataFrame({"start_seconds": edges[:-1], "end_seconds": edges[1:]})
        for value in values + (["uncertain"] if column == "group" else []):
            counts[value] = np.histogram(predicted.peak_seconds[predicted[column] == value], edges)[0]
        kind = "groups" if column == "group" else "species"
        counts.to_csv(out / f"predicted_{kind}.csv", index=False, float_format="%.6g")
        figure, axes = plt.subplots(len(values), 1, figsize=(12, 1.8 * len(values) + 1), sharex=True)
        for axis, value in zip(np.atleast_1d(axes), values):
            shade_training(axis, blocks)
            axis.stairs(counts[value] * 3600 / np.diff(edges), edges / 3600, color=BLUE)
            total = int(counts[value].sum())
            axis.set_title(f"{value} (predicted; {total} candidates)", fontsize=10)
            axis.set_ylabel("per hour")
        axes[-1].set_xlabel("elapsed recording time (hours)")
        figure.suptitle(title)
        save(figure, out / f"predicted_{kind}.png")

    # 6: does the pattern hold across bin widths and thresholds?
    base = tables[main_width]
    rows, curves = [], {}
    for threshold in [*settings["compare_thresholds"], chosen]:
        _, merged = merge_windows(windows, threshold, gap)
        for minutes in widths:
            table = bin_table(merged.peak_seconds, calls, duration, 60 * minutes)
            level = activity_level(table.candidates, table.length_seconds, high, low)
            peak = table.candidates_per_hour.idxmax()
            annotated_high = tables[minutes].annotated_level == "high"
            rows.append({
                "threshold": threshold, "bin_minutes": minutes, "candidates": len(merged),
                "peak_start_hours": table.start_seconds[peak] / 3600,
                "peak_per_hour": table.candidates_per_hour[peak],
                "high_bins": int((level == "high").sum()), "low_bins": int((level == "low").sum()),
                "high_start_hours": table.start_seconds[level == "high"].min() / 3600,
                "spearman_with_annotated": table.candidates.corr(table.annotated_calls, "spearman"),
                "high_bins_also_high_in_annotated":
                    float(annotated_high[level == "high"].mean()) if (level == "high").any() else np.nan,
            })
            if minutes == main_width:
                curves[threshold] = table
    sensitivity = pd.DataFrame(rows).sort_values(["threshold", "bin_minutes"])
    sensitivity.to_csv(out / "sensitivity.csv", index=False, float_format="%.6g")
    figure, axis = plt.subplots(figsize=(13, 4))
    for threshold, table in sorted(curves.items()):
        steps(axis, table, "candidates_per_hour", label=f"threshold {threshold}")
    axis.set(xlabel="elapsed recording time (hours)", ylabel="candidates per hour",
             title=f"Candidate calls at three thresholds, {main_width}-minute bins")
    axis.legend()
    save(figure, out / "thresholds.png")

    # 7: background noise
    level = pd.read_csv(outputs / "eda" / "sound_level.csv")
    band = level.groupby((level.start_seconds // (60 * main_width)).astype(int))
    noise = base[["start_seconds", "candidates_per_hour", "annotated_per_hour",
                  "candidates_per_annotated_call"]].copy()
    noise["background_2_10khz_db"] = band.background_2_10khz_db.median().to_numpy()[:len(noise)]
    noise.to_csv(out / "noise.csv", index=False, float_format="%.6g")
    correlation = noise.drop(columns="start_seconds").corr("spearman").background_2_10khz_db
    figure, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    hours = (base.start_seconds + base.length_seconds / 2) / 3600
    axes[0].plot(hours, noise.background_2_10khz_db, color=GREY)
    axes[0].set(ylabel="dB (relative)", title="Background level, 2 to 10 kHz")
    steps(axes[1], base, "annotated_per_hour", color=GREY, label="annotated calls")
    steps(axes[1], base, "candidates_per_hour", color=BLUE, label="candidate calls")
    axes[1].set(xlabel="elapsed recording time (hours)", ylabel="calls per hour")
    axes[1].legend()
    save(figure, out / "noise.png")

    # Why does the count fall short in busy periods: calls sharing an interval, or calls missed?
    intervals = pd.read_csv(outputs / "detection" / "unit01_merged_candidate_intervals.csv")
    held, covered = calls_inside(intervals, np.sort(calls))
    final = hourly.start_seconds.iloc[-1]
    merging = {}
    for name, mine, theirs in (("before_final_bin", intervals.peak_seconds < final, np.sort(calls) < final),
                               ("final_bin", intervals.peak_seconds >= final, np.sort(calls) >= final)):
        merging[name] = {
            "share_of_calls_inside_an_interval": float(covered[theirs].mean()),
            "intervals_holding_two_or_more_calls": float((held[mine] >= 2).mean()),
            "mean_calls_per_interval_holding_a_call": float(held[mine][held[mine] > 0].mean())}

    last = hourly.iloc[-1]
    earlier = hourly.iloc[:-1]
    summary = {
        "duration_seconds": duration, "candidates": len(peaks), "annotated_calls": len(calls),
        "rule": {"high_ratio": high, "low_ratio": low},
        "mean_candidates_per_hour": len(peaks) * 3600 / duration,
        "mean_annotated_per_hour": len(calls) * 3600 / duration,
        "last_bin_of_hourly": {"length_seconds": float(last.length_seconds),
                               "candidates": int(last.candidates),
                               "annotated_calls": int(last.annotated_calls),
                               "candidates_per_annotated_call": float(last.candidates_per_annotated_call)},
        "earlier_candidates_per_annotated_call":
            float(earlier.candidates.sum() / earlier.annotated_calls.sum()),
        "merging": merging,
        "spearman_with_noise": correlation.drop("background_2_10khz_db").to_dict(),
        "uncertain_share": share,
        "high_periods": {m: t.start_seconds[t.candidate_level == "high"].div(3600).round(3).tolist()
                         for m, t in tables.items()},
        "low_periods": {m: t.start_seconds[t.candidate_level == "low"].div(3600).round(3).tolist()
                        for m, t in tables.items()},
    }
    (out / "phenology_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "phenology_config_used.yaml").write_text(
        yaml.safe_dump({k: config[k] for k in ("seed", "inference", "phenology")}), encoding="utf-8")
    print(json.dumps(summary))
    print(hourly.round(2).to_string(index=False))
    print(sensitivity.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
