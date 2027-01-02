"""One row per candidate: detection, tentative prediction, names and listening review."""

import numpy as np
import pandas as pd

# Column names of the final table and what they mean (also written as the data dictionary)
COLUMNS = {
    "candidate_id": "Identifier of the merged candidate interval",
    "start_time_seconds": "Start, in elapsed recording time",
    "end_time_seconds": "End, in elapsed recording time",
    "duration_seconds": "End minus start",
    "detection_probability": "Highest detector window probability in the interval; not calibrated for new audio",
    "predicted_label": "eBird code predicted by AST among locally expected species (regional view), "
                       'or "uncertain". Unverified',
    "scientific_name": "Scientific name of the predicted label; empty when uncertain or unmapped",
    "common_name": "Common name of the predicted label; empty when uncertain or unmapped",
    "classification_confidence": "Highest regional-view score, also when uncertain; not a probability",
    "model_version": "Classifier, its revision and preprocessing version",
    "review_status": '"unreviewed", or the answer of one non-expert listener: '
                     '"reviewed: bird_call", "reviewed: not_bird" or "reviewed: unsure"',
    "split": "Time block of the peak: train, val or test",
    "taxonomy_status": 'mapped, changed code, ambiguous, unmapped, or "not applicable" when uncertain',
    "group": 'thrush, warbler, sparrow, other, or "uncertain"; from the predicted family',
    "detector_version": "First 8 characters of the detector checkpoint's SHA-256",
    "review_clip_id": "Listening-review clip matched to this candidate by time; empty if none",
}


def review_matches(intervals, review, tolerance):
    """{candidate_id: (answer, clip)} for reviewed events, matched by time.

    The review was made on an earlier candidate list, so its candidate IDs do not apply
    here. A clip counts for a candidate whose peak is within `tolerance` of the middle of
    what the listener judged; each clip and candidate is used once, closest first."""
    pairs = sorted((abs(peak - clip.event_seconds), cid, clip.review_id, clip.answer)
                   for cid, peak in zip(intervals.candidate_id, intervals.peak_seconds)
                   for clip in review.itertuples() if abs(peak - clip.event_seconds) <= tolerance)
    matched, used = {}, set()
    for _, cid, clip_id, answer in pairs:
        if cid not in matched and clip_id not in used:
            matched[cid] = (answer, clip_id)
            used.add(clip_id)
    return matched


def integrate(intervals, predictions, mapping, review, model_version, detector_version, tolerance):
    """Final table, in the order of the candidate list."""
    if sorted(predictions.candidate_id) != sorted(intervals.candidate_id):
        raise ValueError("Predictions do not cover exactly the candidates; rerun classification")
    predicted = predictions.set_index("candidate_id").loc[intervals.candidate_id]
    names = mapping.set_index("original_label")
    matches = review_matches(intervals, review, tolerance)
    rows = []
    for c, p in zip(intervals.itertuples(), predicted.itertuples()):
        answer, clip = matches.get(c.candidate_id, ("", ""))
        entry = None if p.predicted == "uncertain" else names.loc[p.predicted]
        rows.append({
            "candidate_id": c.candidate_id, "start_time_seconds": c.start_seconds,
            "end_time_seconds": c.end_seconds, "duration_seconds": c.duration_seconds,
            "detection_probability": c.max_probability, "predicted_label": p.predicted,
            "scientific_name": "" if entry is None else entry.scientific_name,
            "common_name": "" if entry is None else entry.common_name,
            "classification_confidence": p.score_1, "model_version": model_version,
            "review_status": f"reviewed: {answer}" if answer else "unreviewed", "split": c.split,
            "taxonomy_status": "not applicable" if entry is None else entry.status,
            "group": p.group, "detector_version": detector_version, "review_clip_id": clip})
    return pd.DataFrame(rows, columns=list(COLUMNS))


def validate(table, intervals, counts):
    """{check: passed}. `counts` gives the candidate totals reported by other files."""
    checks = {
        "unique candidate IDs": table.candidate_id.is_unique,
        "no candidate lost or added": table.candidate_id.tolist() == intervals.candidate_id.tolist(),
        "start before end": (table.start_time_seconds < table.end_time_seconds).all(),
        "detection probability within 0 and 1": table.detection_probability.between(0, 1).all(),
        "classification score within 0 and 1": table.classification_confidence.between(0, 1).all(),
        "duration equals end minus start": np.allclose(
            table.duration_seconds, table.end_time_seconds - table.start_time_seconds),
    }
    checks.update({f"row count matches {name}": len(table) == count for name, count in counts.items()})
    return {name: bool(passed) for name, passed in checks.items()}


def dictionary():
    return pd.DataFrame({"column": list(COLUMNS), "meaning": list(COLUMNS.values())})
