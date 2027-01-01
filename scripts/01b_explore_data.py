"""Explore Unit 01: plots, sound level through the night, and possible alarms.

Writes to outputs/eda. Nothing is removed from the annotations.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from scipy.signal import stft

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_annotations, load_config, read_audio, resolve_path
from biosonic.features import clip_to_pcen

BLUE, GREY = "#2a78d6", "#6b6b6b"
WORKERS = 4
# Annotated frequencies lie on the grid of a 512-point FFT at 24 kHz.
GRID_HZ = 24000 / 512


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_activity(calls, duration, width, out):
    edges = np.append(np.arange(0, duration, width), duration)
    counts, _ = np.histogram(calls.time_s, edges)
    table = pd.DataFrame({"start_seconds": edges[:-1], "end_seconds": edges[1:],
                          "annotated_calls": counts})
    table["calls_per_hour"] = counts / np.diff(edges) * 3600
    table.to_csv(out / "calls_per_10min.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(edges[:-1] / 3600, counts, np.diff(edges) / 3600 * 0.9, align="edge", color=BLUE)
    ax.set(xlabel="Elapsed recording time (hours)", ylabel=f"Annotated calls per {width / 60:g} min",
           title="Unit 01: annotated flight calls through the recording (last bin is shorter)")
    save(fig, out / "calls_per_10min.png")


def plot_frequency(calls, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(calls.freq_hz / 1000, np.arange(0, 12.01, 0.2), color=BLUE)
    axes[0].set(xlabel="Annotated centre frequency (kHz)", ylabel="Calls", title="Call frequency")
    axes[1].scatter(calls.time_s / 3600, calls.freq_hz / 1000, s=3, alpha=0.4, color=BLUE)
    axes[1].set(xlabel="Elapsed recording time (hours)", ylabel="Centre frequency (kHz)",
                title="Annotated frequency through the recording")
    save(fig, out / "call_frequency.png")


def plot_gaps(times, out):
    gaps = np.diff(times)
    gaps = gaps[gaps > 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gaps, np.geomspace(gaps.min(), gaps.max(), 50), color=BLUE)
    ax.axvline(1.0, color=GREY, linestyle="--", label="1 s clip length")
    ax.set(xscale="log", xlabel="Gap to the next call (seconds, log scale)", ylabel="Calls",
           title="Gaps between consecutive annotated calls")
    ax.legend()
    save(fig, out / "call_gaps.png")


def pick_examples(calls, duration, settings, rng):
    """One call and one background moment from each equal slice of the night."""
    n, half = settings["examples_per_type"], settings["example_seconds"] / 2
    slices = np.linspace(half, duration - half, n + 1)
    call_times, background = [], []
    for low, high in zip(slices[:-1], slices[1:]):
        inside = calls.time_s[calls.time_s.between(low, high)]
        call_times.append(float(rng.choice(inside)))
        while True:
            t = rng.uniform(low, high)
            if np.abs(calls.time_s - t).min() >= settings["background_min_distance_seconds"]:
                background.append(float(t))
                break
    return call_times, background


def plot_examples(audio, times, calls, config, title, path):
    f, seconds = config["features"], config["exploration"]["example_seconds"]
    fig, axes = plt.subplots(3, len(times), figsize=(3 * len(times), 8), squeeze=False)
    for col, t in enumerate(times):
        y, sr = read_audio(audio, t - seconds / 2, seconds)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=f["n_fft"], power=1,
                                             hop_length=f["hop_length"], n_mels=f["n_mels"])
        pcen = clip_to_pcen(y, config)
        axes[0, col].plot(np.arange(len(y)) / sr, y, linewidth=0.5, color=BLUE)
        axes[0, col].set_xlim(0, seconds)
        near = calls[(calls.time_s - t).abs() < 1e-6]
        label = f"\ncall at {near.freq_hz.iloc[0] / 1000:.1f} kHz" if len(near) else ""
        axes[0, col].set_title(f"{t / 3600:.2f} h{label}", fontsize=9)
        for row, image in ((1, librosa.amplitude_to_db(mel, ref=np.max)), (2, pcen)):
            librosa.display.specshow(image, sr=sr, hop_length=f["hop_length"], x_axis="time",
                                     y_axis="mel", ax=axes[row, col], cmap="magma")
            if col:
                axes[row, col].set(ylabel="", yticklabels=[])
    for row, name in enumerate(("Waveform", "Mel (dB)\nHz", "PCEN\nHz")):
        axes[row, 0].set_ylabel(name)
    fig.suptitle(title)
    save(fig, path)


def scan_range(job):
    """Background level per chunk, and click strength per 10 ms, for one time range."""
    audio, start_frame, stop_frame, chunk = job
    rows, strength = [], []
    with sf.SoundFile(audio) as f:
        sr, step = f.samplerate, f.samplerate // 100
        freqs = np.fft.rfftfreq(1024, 1 / sr)
        window = np.hanning(1024).astype("float32")
        f.seek(start_frame)
        for position in range(start_frame, stop_frame, chunk):
            y = f.read(min(chunk, stop_frame - position), dtype="float32")
            # The second difference brings out sharp clicks over calls and low noise.
            jump = np.abs(np.diff(y, 2, prepend=[y[0], y[0]]))
            jump = jump[: len(jump) // step * step].reshape(-1, step).max(axis=1)
            strength.append((jump / np.median(jump)).astype("float32"))
            blocks = y[: len(y) // 1024 * 1024].reshape(-1, 1024)
            # The median over time ignores brief events such as single calls.
            spectrum = np.median(np.abs(np.fft.rfft(blocks * window, axis=1)) ** 2, axis=0)
            band = (freqs >= 2000) & (freqs < 10000)
            rows.append({
                "start_seconds": position / sr,
                "rms_db": 10 * np.log10(np.mean(y**2) + 1e-20),
                "background_below_1khz_db": 10 * np.log10(spectrum[freqs < 1000].sum() + 1e-20),
                "background_2_10khz_db": 10 * np.log10(spectrum[band].sum() + 1e-20),
                "peak": float(np.abs(y).max()),
            })
    return rows, np.concatenate(strength)


def scan_recording(audio, chunk_seconds, out):
    """Read the recording once, in parallel ranges, without holding it in memory."""
    info = sf.info(str(audio))
    chunk = round(chunk_seconds * info.samplerate)
    bounds = np.linspace(0, -(-info.frames // chunk), WORKERS + 1).astype(int) * chunk
    jobs = [(str(audio), int(a), int(min(b, info.frames)), chunk)
            for a, b in zip(bounds[:-1], bounds[1:])]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(scan_range, jobs))
    table = pd.DataFrame([row for rows, _ in results for row in rows])
    table.to_csv(out / "sound_level.csv", index=False, float_format="%.4f")
    fig, ax = plt.subplots(figsize=(10, 4))
    hours = table.start_seconds / 3600
    ax.plot(hours, table.background_below_1khz_db, color=GREY, label="Below 1 kHz")
    ax.plot(hours, table.background_2_10khz_db, color=BLUE, label="2 to 10 kHz (call band)")
    ax.set(xlabel="Elapsed recording time (hours)", ylabel="Median level (dB, relative)",
           title="Background sound level per minute")
    ax.legend()
    save(fig, out / "sound_level.png")
    return np.concatenate([strength for _, strength in results])


def repetition_scores(strength, longest_seconds):
    """Score how strongly clicks repeat at each delay of 5 s or more (10 ms steps)."""
    x = np.where(strength > 1.5, np.minimum(strength, 6), 0)
    x = x - np.convolve(x, np.ones(501) / 501, "same")
    size = 2 ** int(np.ceil(np.log2(2 * len(x))))
    match = np.fft.irfft(np.abs(np.fft.rfft(x, size)) ** 2, size)
    match = match[500 : int(longest_seconds * 100) + 1]
    centre = np.median(match)
    return (match - centre) / (1.4826 * np.median(np.abs(match - centre)))


def pop_check(strength, longest_seconds, out):
    """Look for the hardware pops, exactly 30 s apart, reported by the dataset authors.

    Weak pops are also added artificially, to prove the search would notice them.
    """
    def at_30s(scores):
        return float(scores[2498:2503].max())  # 29.98 to 30.02 s

    scores = repetition_scores(strength, longest_seconds)
    delays = np.arange(len(scores)) / 100 + 5
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(delays, scores, color=BLUE, linewidth=0.7)
    ax.axvline(30, color=GREY, linestyle="--", label="30 s (pops reported in the paper)")
    ax.set(xlabel="Delay (seconds)", ylabel="Repetition score", title="Do sharp clicks repeat regularly?")
    ax.legend()
    save(fig, out / "click_repetition.png")
    with_pops = strength.copy()
    with_pops[1234::3000] = np.maximum(with_pops[1234::3000], 2.5)
    return {
        "score_at_30s": at_30s(scores),
        "highest_score": float(scores.max()),
        "highest_score_delay_seconds": float(delays[scores.argmax()]),
        "score_at_30s_with_added_weak_pops": at_30s(repetition_scores(with_pops, longest_seconds)),
    }


def measure_calls(job):
    """Find the strongest brief sound near each annotated time."""
    audio, times = job
    rows = []
    with sf.SoundFile(audio) as f:
        for t in times:
            start = int((t - 0.5) * f.samplerate)
            if start < 0 or start + f.samplerate > f.frames:
                rows.append((np.nan, np.nan, np.nan))
                continue
            f.seek(start)
            freqs, at, z = stft(f.read(f.samplerate, dtype="float32"), f.samplerate,
                                nperseg=512, noverlap=384)
            level = 20 * np.log10(np.abs(z) + 1e-9)
            level -= np.median(level, axis=1, keepdims=True)
            level = (level[:, :-2] + level[:, 1:-1] + level[:, 2:]) / 3
            at = at[1:-1] - 0.5
            band = (freqs > 1500) & (freqs < 11000)
            near = np.abs(at) < 0.25
            part = level[band][:, near]
            i, j = np.unravel_index(part.argmax(), part.shape)
            rows.append((freqs[band][i], at[near][j], part[i, j]))
    return rows


def check_annotations_against_audio(audio, calls, out):
    """Compare annotated time and frequency with what is measured in the audio."""
    parts = np.array_split(calls.time_s.to_numpy(), WORKERS)
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [r for part in pool.map(measure_calls, [(str(audio), p) for p in parts]) for r in part]
    table = calls.copy()
    table[["measured_freq_hz", "time_offset_s", "contrast_db"]] = rows
    table["freq_difference_hz"] = table.freq_hz - table.measured_freq_hz
    table.to_csv(out / "annotation_vs_audio.csv", index=False, float_format="%.4f")
    clear = table[table.contrast_db > 12]
    period = pd.cut(clear.time_s / 3600, [0, 2, 4, 6, 8, 10, 11])
    summary = clear.groupby(period, observed=True).agg(
        clear_calls=("freq_hz", "size"),
        median_freq_difference_hz=("freq_difference_hz", "median"),
        median_time_offset_s=("time_offset_s", "median"),
        share_within_0_1s=("time_offset_s", lambda x: (x.abs() <= 0.1).mean()),
    ).rename_axis("hours").reset_index()
    summary.to_csv(out / "annotation_vs_audio_summary.csv", index=False, float_format="%.4f")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(clear.time_s / 3600, clear.freq_difference_hz / 1000, s=4, alpha=0.4, color=BLUE)
    ax.axhline(0, color=GREY, linestyle="--")
    ax.set(ylim=(-4, 4), xlabel="Elapsed recording time (hours)", ylabel="Annotated minus measured (kHz)",
           title="Annotated frequency compared with the audio (clear calls only)")
    save(fig, out / "annotation_frequency_error.png")
    return summary


def same_frequency_groups(calls):
    """Annotation grid frequencies used far more often than their neighbours."""
    index = np.rint(calls.freq_hz / GRID_HZ).astype(int)
    counts = np.bincount(index, minlength=257)
    padded = np.pad(counts.astype(float), 5)
    around = np.array([np.delete(padded[i:i + 11], 5).mean() for i in range(len(counts))])
    table = pd.DataFrame({"freq_hz": np.arange(len(counts)) * GRID_HZ, "calls": counts,
                          "neighbour_mean": around, "z": (counts - around) / np.sqrt(around + 1)})
    return table[(table.calls >= 10) & (table.z > 4)]


def interval_counts(times, freqs, tolerance, longest):
    """Count same-frequency call pairs for each separation, in 1 s steps."""
    counts = np.zeros(int(longest) + 1, dtype=int)
    ends = np.searchsorted(times, times + longest, side="right")
    for i, end in enumerate(ends):
        same = np.abs(freqs[i + 1:end] - freqs[i]) <= tolerance
        lags = np.rint(times[i + 1:end][same] - times[i]).astype(int)
        np.add.at(counts, lags, 1)
    return counts


def regular_intervals(calls, settings, rng):
    """Separations more common than when frequencies are shuffled between nearby calls.

    Separations under 10 s are skipped: one bird calling repeatedly is expected there.
    """
    times, freqs = calls.time_s.to_numpy(), calls.freq_hz.to_numpy()
    args = settings["same_frequency_hz"], settings["max_interval_seconds"]
    observed = interval_counts(times, freqs, *args)
    # Shuffle inside blocks of 100 calls to keep slow changes through the night.
    block = np.arange(len(freqs)) // 100
    null = np.array([
        interval_counts(times, freqs[np.lexsort((rng.random(len(freqs)), block))], *args)
        for _ in range(settings["null_repeats"])
    ])
    z = (observed - null.mean(0)) / np.sqrt(null.var(0) + 1)
    table = pd.DataFrame({"interval_seconds": np.arange(len(observed)), "pairs": observed,
                          "expected_pairs": null.mean(0), "z": z})
    return table[10:].sort_values("z", ascending=False), float((null[:, 10:] - null.mean(0)[10:]).max())


def main():
    config = load_config()
    settings = config["exploration"]
    np.random.seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    audio = resolve_path(config["paths"]["audio"])
    out = resolve_path(config["paths"]["outputs_dir"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    calls = load_annotations(resolve_path(config["paths"]["annotations"]))
    calls = calls.sort_values("time_s", ignore_index=True)
    duration = sf.info(str(audio)).duration

    plot_activity(calls, duration, settings["activity_bin_seconds"], out)
    plot_frequency(calls, out)
    plot_gaps(calls.time_s.to_numpy(), out)
    call_times, background = pick_examples(calls, duration, settings, rng)
    plot_examples(audio, call_times, calls, config, "Annotated calls (centred)", out / "examples_calls.png")
    plot_examples(audio, background, calls, config, "Background moments", out / "examples_background.png")
    strength = scan_recording(audio, settings["level_chunk_seconds"], out)
    pops = pop_check(strength, settings["pop_max_delay_seconds"], out)
    agreement = check_annotations_against_audio(audio, calls, out)

    groups = same_frequency_groups(calls)
    groups.to_csv(out / "suspect_frequencies.csv", index=False)
    intervals, null_max = regular_intervals(calls, settings, rng)
    intervals.head(20).to_csv(out / "suspect_intervals.csv", index=False)
    gaps = np.diff(calls.time_s)
    summary = {
        "calls": len(calls),
        "calls_after_hour_10": int((calls.time_s >= 36000).sum()),
        "gaps_under_1s": int((gaps < 1).sum()),
        "median_gap_seconds": float(np.median(gaps)),
        "median_frequency_hz": float(calls.freq_hz.median()),
        "calls_below_2khz": int((calls.freq_hz < 2000).sum()),
        "calls_2_to_5khz": int(calls.freq_hz.between(2000, 5000, inclusive="left").sum()),
        "calls_5khz_and_above": int((calls.freq_hz >= 5000).sum()),
        "pop_check": pops,
        "largest_excess_pairs_in_shuffles": null_max,
        "example_call_seconds": call_times,
        "example_background_seconds": background,
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Frequency suspects:\n", groups.to_string(index=False))
    print("Annotations against audio:\n", agreement.to_string(index=False))
    print("Most regular intervals:\n", intervals.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
