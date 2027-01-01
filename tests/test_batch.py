import numpy as np
import pandas as pd
import pytest

from biosonic.batch import load_parts, prediction_rows, score_all

TABLE = pd.DataFrame({"candidate_id": [f"c{i}" for i in range(5)], "start_seconds": range(5),
                      "end_seconds": range(1, 6), "peak_seconds": np.arange(5) + 0.5,
                      "split": "train"})


def score_one(row):
    return np.array([0.01 * row.start_seconds, 0.05, 0.02])


def test_resumes_after_interruption_without_rescoring(tmp_path):
    seen = []

    def stops_at_third(row):
        if row.candidate_id == "c3":
            raise KeyboardInterrupt
        return score_one(row)

    with pytest.raises(KeyboardInterrupt):
        score_all(TABLE, stops_at_third, tmp_path, {"v": 1}, 2, lambda text: None)
    assert sorted(load_parts(tmp_path)) == ["c0", "c1"]
    done = score_all(TABLE, lambda r: seen.append(r.candidate_id) or score_one(r),
                     tmp_path, {"v": 1}, 2, lambda text: None)
    assert seen == ["c2", "c3", "c4"] and len(done) == 5


def test_different_settings_are_not_mixed(tmp_path):
    score_all(TABLE, score_one, tmp_path, {"v": 1}, 5, lambda text: None)
    with pytest.raises(SystemExit):
        score_all(TABLE, score_one, tmp_path, {"v": 2}, 5, lambda text: None)


def test_every_candidate_has_a_row_and_low_scores_are_uncertain(tmp_path):
    done = score_all(TABLE, score_one, tmp_path, {"v": 1}, 5, lambda text: None)
    result = prediction_rows(TABLE, done, ["a", "b", "c"], 2, 0.045)
    assert len(result) == 5
    assert result.predicted.tolist() == ["b"] * 5
    assert prediction_rows(TABLE, done, ["a", "b", "c"], 2, 0.06).predicted.unique() == ["uncertain"]
    assert result.label_1.tolist()[0] == "b" and result.score_2.iloc[0] == pytest.approx(0.02)
