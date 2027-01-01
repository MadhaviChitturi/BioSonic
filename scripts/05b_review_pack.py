"""Build the blind listening review: WAV clips, spectrograms, offline page and hidden key."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_annotations, load_config, read_audio, resolve_path
from biosonic.review import choose_review_clips, normalise_volume, review_pools


def draw_spectrogram(samples, sr, path):
    """Level above each frequency's own median, so steady noise stays dark."""
    level = librosa.amplitude_to_db(np.abs(librosa.stft(samples, n_fft=512, hop_length=64)),
                                    ref=1.0, amin=1e-7, top_db=None)
    level -= np.median(level, axis=1, keepdims=True)
    seconds = len(samples) / sr
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.imshow(level, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=30,
              extent=(0, seconds, 0, sr / 2000))
    for x in (seconds / 2 - 0.5, seconds / 2 + 0.5):
        ax.axvline(x, color="white", ls="--", lw=1)
    ax.set(xlabel="Seconds", ylabel="kHz")
    fig.tight_layout()
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 85})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild even if answers exist")
    args = parser.parse_args()
    config = load_config()
    outputs, settings = resolve_path(config["paths"]["outputs_dir"]), config["review"]
    if settings["split"] == "test":
        raise SystemExit("The review must not use the test split")
    detection, out = outputs / "detection", outputs / "review"
    if (out / "review_answers.csv").exists() and not args.force:
        raise SystemExit("review_answers.csv exists; use --force to rebuild the pack anyway")
    for folder in ("audio", "spectrograms"):
        (out / folder).mkdir(parents=True, exist_ok=True)

    calls = load_annotations(resolve_path(config["paths"]["annotations"])).time_s.to_numpy()
    pool = review_pools(pd.read_csv(detection / "unit01_merged_candidate_intervals.csv"),
                        pd.read_csv(detection / "unit01_window_probabilities.csv"),
                        calls, pd.read_csv(outputs / "split_blocks.csv"), config)
    key = choose_review_clips(pool, config)
    pack = hashlib.sha256(key.to_csv(index=False).encode()).hexdigest()[:8]
    key.insert(0, "pack_id", pack)

    audio, length = resolve_path(config["paths"]["audio"]), settings["clip_seconds"]
    for row in key.itertuples():
        samples, sr = read_audio(audio, row.event_seconds - length / 2, length)
        samples = normalise_volume(samples, settings["peak_level"])
        sf.write(out / "audio" / f"{row.review_id}.wav", samples, sr, subtype="PCM_16")
        draw_spectrogram(samples, sr, out / "spectrograms" / f"{row.review_id}.jpg")

    page = (Path(__file__).parent / "review_template.html").read_text(encoding="utf-8")
    page = page.replace("__PACK__", pack).replace("__IDS__", json.dumps(key.review_id.tolist()))
    (out / "review.html").write_text(page, encoding="utf-8")
    key.to_csv(out / "review_key_DO_NOT_OPEN.csv", index=False)
    pool.category.value_counts().rename_axis("category").rename("available").to_frame().assign(
        chosen=key.category.value_counts()).to_csv(out / "review_pool_counts.csv")
    (out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print((out / "review_pool_counts.csv").read_text())
    print(key.groupby("category")[["event_seconds", "probability"]].describe(
        percentiles=[0.5]).round(2).T.to_string())
    print(f"Pack {pack}: open {out / 'review.html'}")


if __name__ == "__main__":
    main()
