import pandas as pd
import pytest

from biosonic.integrate import COLUMNS, integrate, review_matches, validate

INTERVALS = pd.DataFrame({"candidate_id": ["a", "b"], "start_seconds": [0.0, 5.0],
                          "end_seconds": [1.0, 6.0], "duration_seconds": [1.0, 1.0],
                          "max_probability": [0.99, 0.995], "peak_seconds": [0.5, 5.5],
                          "split": ["train", "test"]})
PREDICTIONS = pd.DataFrame({"candidate_id": ["b", "a"], "predicted": ["swathr", "uncertain"],
                            "score_1": [0.4, 0.01], "group": ["thrush", "uncertain"]})
MAPPING = pd.DataFrame({"original_label": ["swathr"], "scientific_name": ["Catharus ustulatus"],
                        "common_name": ["Swainson's Thrush"], "status": ["mapped"]})
REVIEW = pd.DataFrame({"review_id": ["clip_01", "clip_02"], "event_seconds": [5.4, 30.0],
                       "answer": ["unsure", "bird_call"]})


def test_table_and_checks():
    table = integrate(INTERVALS, PREDICTIONS, MAPPING, REVIEW, "m", "d", 0.5)
    assert list(table.columns) == list(COLUMNS) and table.candidate_id.tolist() == ["a", "b"]
    assert table.review_status.tolist() == ["unreviewed", "reviewed: unsure"]
    assert table.common_name.tolist() == ["", "Swainson's Thrush"]
    assert table.taxonomy_status.tolist() == ["not applicable", "mapped"]
    assert all(validate(table, INTERVALS, {"x": 2}).values())
    assert not validate(table.iloc[:1], INTERVALS, {"x": 2})["no candidate lost or added"]


def test_missing_prediction_stops():
    with pytest.raises(ValueError):
        integrate(INTERVALS, PREDICTIONS.iloc[:1], MAPPING, REVIEW, "m", "d", 0.5)


def test_one_clip_serves_one_candidate():
    close = pd.DataFrame({"candidate_id": ["a", "b"], "peak_seconds": [5.2, 5.5]})
    assert list(review_matches(close, REVIEW, 0.5)) == ["b"]
