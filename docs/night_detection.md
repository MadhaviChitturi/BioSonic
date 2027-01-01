# Night-long detection: Unit 01, threshold 0.5

**These are the first results, at the initial threshold.** Phase 5b changed the setting to 0.99 and regenerated the candidate files; see `docs/detection_review.md` for current scores.

Produced by `scripts/05_detect.py`. The summary files quoted here are kept in `outputs/detection/threshold_0.5/`.

## Method

- 1 s windows every 0.5 s: 78,569 windows, the same feature function as training. The last 0.1 s of the recording does not fill a window.
- Every window probability is in `unit01_window_probabilities.csv`, so the threshold and merging can change without running the model again.
- Windows at or above 0.5 are merged when they overlap or touch. One low window between two high ones is therefore bridged.
- Mean probability and window count cover only windows at or above the threshold. Peak time is the centre of the most probable window, and it decides the split.

## Candidates (`detection_summary.json`)

12,003 windows form 5,568 candidate intervals. Median length is 1.5 s, 90% are at most 2.5 s, and the longest is 44 s. 2,339 are a single window. These are candidate calls, not bird counts.

## Event scores (`event_metrics.csv`)

Interval peak matched one-to-one with annotated time, within 0.5 s:

| Split | Calls | Intervals | Precision | Recall | F1 | False alarms per hour | Calls inside an interval |
|---|---|---|---|---|---|---|---|
| Train | 2,050 | 3,586 | 0.316 | 0.552 | 0.402 | 364 | 98.9% |
| Validation | 445 | 1,088 | 0.335 | 0.822 | 0.477 | 310 | 94.2% |
| Test | 431 | 894 | 0.351 | 0.729 | 0.474 | 316 | 92.6% |

F1 at other tolerances:

| Split | 0.25 s | 0.5 s | 1.0 s |
|---|---|---|---|
| Train | 0.324 | 0.402 | 0.404 |
| Validation | 0.358 | 0.477 | 0.479 |
| Test | 0.380 | 0.474 | 0.482 |

Peaks lie on a 0.5 s grid, so the 0.25 s tolerance is at the limit of what the method can resolve.

## Reading the results

- **Precision is much lower than on clips** (test 0.351 against 0.936 in `docs/detector.md`). Clips were half calls; a real night is mostly background, so a small error rate per window gives many false alarms.
- **Merging limits recall.** An interval can match only one call. Most calls are inside an interval even when they are not matched, most clearly in train, which contains the dense dawn period.
- **False alarms are concentrated early** (`detections_per_hour.csv`): 870 of 893 intervals in the first hour, against 143 of 511 in the last. The start of the night is also louder (`docs/data_notes.md`), but the cause has not been checked.
- **Raw candidate counts do not follow the annotated activity.** The first hour has the most intervals and the fewest annotated calls. Do not use this version for activity analysis before the threshold review.
- **A false alarm means no annotated call was matched.** Some may be unannotated birds; Phase 5a checks by ear.
- Test scores here are for reporting only. Choose the threshold on validation blocks.
