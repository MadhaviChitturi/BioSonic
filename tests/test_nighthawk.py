import numpy as np
import pytest
import soundfile as sf

from biosonic.data import load_config, resolve_path
from biosonic.nighthawk import choose_prediction, cut_clip, prediction_table, run_nighthawk

SETTINGS = load_config()["nighthawk"]


def detection(start, end, **levels):
    row = {"start_sec": start, "end_sec": end}
    for level in ("order", "family", "group", "species"):
        row[level], row[f"prob_{level}"] = levels.get(level, (None, None))
    return row


def test_most_specific_decision_at_the_peak_wins():
    thrush = detection(0, 1.4, order=("Passeriformes", 0.99), family=("Turdidae", 0.95))
    species = detection(0.2, 1.4, order=("Passeriformes", 0.99), species=("swathr", 0.85))
    elsewhere = detection(3, 4.4, order=("Passeriformes", 0.99), species=("veery", 0.99))
    assert choose_prediction([thrush, species, elsewhere], 1.0) == ("species", "swathr", 0.85)
    assert choose_prediction([thrush], 1.0) == ("family", "Turdidae", 0.95)
    assert choose_prediction([elsewhere], 1.0) == ("none", "uncertain", None)
    assert choose_prediction([], 1.0)[1] == "uncertain"


def test_clip_has_margin_and_stays_inside(tmp_path):
    samples = np.arange(10 * 100, dtype="int16")
    sf.write(tmp_path / "a.wav", samples, 100, subtype="PCM_16")
    clip, sr, start = cut_clip(tmp_path / "a.wav", 4, 5, 0.5)
    assert (len(clip), sr, start) == (200, 100, 3.5) and round(clip[0] * 32768) == 350
    assert cut_clip(tmp_path / "a.wav", 0.2, 1, 0.5)[2] == 0
    assert len(cut_clip(tmp_path / "a.wav", 9, 10, 0.5)[0]) == 150


@pytest.mark.skipif(not resolve_path(SETTINGS["python"]).exists(), reason="Nighthawk not installed")
def test_nighthawk_finds_nothing_in_noise():
    noise = np.random.default_rng(0).normal(0, 0.01, 2 * 24000).astype("float32")
    raw = run_nighthawk({"noise": (noise, 24000)}, SETTINGS)
    assert raw["results"][0]["windows"] == 6
    table = prediction_table(raw, {"noise": 1.0})
    assert table.label.tolist() == ["uncertain"] and table.best_order_score[0] < 0.8
