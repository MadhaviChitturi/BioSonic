"""Read the project config, time ranges of long recordings, and call annotations."""

from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=ROOT / "configs" / "config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path):
    """Expand "~" and make relative paths start at the project root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def read_audio(path, start_seconds, duration_seconds):
    """Return (mono float32 samples, sample rate) for one time range.

    Only the requested range is decoded. A range that is not fully inside the
    recording raises ValueError, so callers never get a silently short clip.
    """
    with sf.SoundFile(str(path)) as f:
        start = round(start_seconds * f.samplerate)
        count = round(duration_seconds * f.samplerate)
        if start < 0 or count <= 0 or start + count > f.frames:
            raise ValueError(
                f"range {start_seconds}s + {duration_seconds}s is outside the "
                f"{f.frames / f.samplerate:.3f}s recording"
            )
        f.seek(start)
        samples = f.read(count, dtype="float32", always_2d=True)
        if len(samples) != count:
            raise OSError(f"expected {count} samples, decoded {len(samples)}")
        return samples.mean(axis=1), f.samplerate


def iter_audio(path, chunk_seconds=60.0):
    """Yield (start_seconds, mono float32 samples) for consecutive chunks.

    Chunks do not overlap and cover every sample once; the last may be shorter.
    """
    with sf.SoundFile(str(path)) as f:
        size = round(chunk_seconds * f.samplerate)
        if size <= 0:
            raise ValueError("chunk_seconds must be positive")
        position = 0
        while position < f.frames:
            samples = f.read(size, dtype="float32", always_2d=True)
            if len(samples) == 0:
                raise OSError(f"decoding stopped early at sample {position}")
            yield position / f.samplerate, samples.mean(axis=1)
            position += len(samples)


def load_annotations(path):
    """Return annotations as float columns time_s and freq_hz, in file order.

    Spaces around names and values are ignored. Unreadable values become NaN so
    the data check can count them; nothing is dropped.
    """
    table = pd.read_csv(path, dtype=str, skipinitialspace=True)
    table.columns = table.columns.str.strip()
    names = {"Time (s)": "time_s", "Freq (Hz)": "freq_hz"}
    missing = set(names) - set(table.columns)
    if missing:
        raise ValueError(f"missing annotation columns: {sorted(missing)}")
    table = table[list(names)].rename(columns=names)
    return table.apply(lambda c: pd.to_numeric(c.str.strip(), errors="coerce"))
