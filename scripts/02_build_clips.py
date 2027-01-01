"""Build the labelled clip dataset: clip table, PCEN features and labels."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.clips import SPLITS, choose_clips, make_blocks
from biosonic.data import load_annotations, load_config, resolve_path
from biosonic.features import clip_to_pcen

WORKERS = 4


def extract(job):
    """Features for one group of clips, read one clip at a time."""
    audio, starts, count, config = job
    features = []
    with sf.SoundFile(audio) as f:
        for start in starts:
            f.seek(start)
            features.append(clip_to_pcen(f.read(count, dtype="float32"), config))
    return np.stack(features)


def main():
    config = load_config()
    paths = config["paths"]
    audio = resolve_path(paths["audio"])
    processed, outputs = resolve_path(paths["processed_dir"]), resolve_path(paths["outputs_dir"])
    processed.mkdir(parents=True, exist_ok=True)
    (outputs / "dataset").mkdir(parents=True, exist_ok=True)
    info = sf.info(str(audio))
    if (info.samplerate, info.channels) != (config["audio"]["sample_rate"], 1):
        raise SystemExit("The recording does not match the sample rate or channels in the config")
    calls = load_annotations(resolve_path(paths["annotations"])).time_s.to_numpy()

    blocks = make_blocks(calls, info.duration, config["split"], config["seed"])
    clips, report = choose_clips(calls, blocks, info.frames, config)

    count = round(config["audio"]["clip_seconds"] * info.samplerate)
    starts = clips.centre_sample.to_numpy() - count // 2
    jobs = [(str(audio), part, count, config) for part in np.array_split(starts, WORKERS * 4)]
    with ProcessPoolExecutor(WORKERS) as pool:
        features = np.concatenate(list(pool.map(extract, jobs)))
    if len(features) != len(clips) or not np.isfinite(features).all():
        raise SystemExit("Feature extraction failed: wrong count or non-finite values")

    # Rows of both arrays follow the row order of the clip table.
    np.save(processed / "unit01_X_pcen.npy", features)
    np.save(processed / "unit01_y_labels.npy", clips.label.to_numpy(dtype=np.int64))
    clips.to_csv(processed / "unit01_clips.csv", index=False)
    blocks.to_csv(outputs / "split_blocks.csv", index=False)

    counts = pd.DataFrame({
        "blocks": blocks.split.value_counts(),
        "annotated_calls": blocks.groupby("split").annotated_calls.sum(),
        "positive_clips": clips[clips.label == 1].split.value_counts(),
        "background_clips": clips[clips.label == 0].split.value_counts(),
    }).loc[list(SPLITS)].rename_axis("split").reset_index()
    counts["call_share"] = counts.annotated_calls / counts.annotated_calls.sum()
    counts.to_csv(outputs / "dataset" / "clip_counts.csv", index=False)
    per_hour = clips.assign(hour=(clips.centre_seconds // 3600).astype(int)).pivot_table(
        index="hour", columns=["split", "label"], values="clip_id", aggfunc="count", fill_value=0)
    per_hour.columns = [f"{s}_{'positive' if y else 'background'}" for s, y in per_hour.columns]
    per_hour.to_csv(outputs / "dataset" / "clips_per_hour.csv")
    report["feature_shape"] = list(features.shape)
    report["feature_range"] = [float(features.min()), float(features.max())]
    (outputs / "dataset" / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (outputs / "dataset" / "config_used.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(counts.to_string(index=False))
    print(per_hour.to_string())


if __name__ == "__main__":
    main()
