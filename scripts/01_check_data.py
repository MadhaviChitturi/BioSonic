"""Verify the Unit 01 files and write outputs/eda/data_check.json."""

import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biosonic.data import load_annotations, load_config, resolve_path

# Checksums published on Zenodo record 1205569, version 3.0.
ZENODO_MD5 = {
    "BirdVox-full-night_flac-audio_unit01.flac": "453ea014550936dec2af285f21df131c",
    "BirdVox-full-night_csv-annotations_unit01.csv": "a8955d08b24a41496be7b91499f18f97",
    "BirdVox-full-night_utc-start-times.csv": "a1847e7f6e095496b3d81ebbe9266e51",
    "BirdVox-full-night_gps-coordinates.csv": "bb99f1148bc90232cffc42b42d8606aa",
    "README.md": "ce5007f87d152fde74da970340f0ee92",
}


def md5(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def main():
    config = load_config()
    paths = config["paths"]
    audio = resolve_path(paths["audio"])
    raw = resolve_path(paths["raw_dir"])
    files = [audio] + [raw / name for name in ZENODO_MD5 if name != audio.name]

    info = sf.info(str(audio))
    calls = load_annotations(resolve_path(paths["annotations"]))
    nyquist = info.samplerate / 2
    checks = {f"md5 {f.name}": md5(f) == ZENODO_MD5[f.name] for f in files}
    checks["sample rate matches config"] = info.samplerate == config["audio"]["sample_rate"]
    checks["mono"] = info.channels == 1
    checks["no missing values"] = not calls.isna().any().any()
    checks["no duplicate rows"] = not calls.duplicated().any()
    checks["times inside recording"] = bool(calls.time_s.between(0, info.duration).all())
    checks["frequencies inside audio band"] = bool(calls.freq_hz.between(0, nyquist).all())

    report = {
        "checks": checks,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "subtype": info.subtype,
        "duration_seconds": info.duration,
        "annotation_count": len(calls),
        "missing_values": int(calls.isna().sum().sum()),
        "duplicate_rows": int(calls.duplicated().sum()),
        "duplicate_times": int(calls.time_s.duplicated().sum()),
        "times_out_of_range": int((~calls.time_s.between(0, info.duration)).sum()),
        "times_in_order": bool(calls.time_s.is_monotonic_increasing),
        "first_call_seconds": float(calls.time_s.min()),
        "last_call_seconds": float(calls.time_s.max()),
        "config": config,
    }
    out = resolve_path(paths["outputs_dir"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    for name, passed in checks.items():
        print("PASS" if passed else "FAIL", name)
    print(json.dumps({k: v for k, v in report.items() if k not in ("checks", "config")}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
