# Detection review and threshold choice (Phase 5)

**Choice: threshold 0.99, merging only consecutive windows, no minimum window count.** It cuts false alarms by about 85% on validation blocks (310 to 45 per hour) while recall falls only from 0.822 to 0.800.

## Listening review

`scripts/05b_review_pack.py` chose 60 clips from validation blocks: 20 matched detections, 20 false positives and 20 missed calls, from the candidates at threshold 0.5. Order was shuffled and categories were hidden. One listener, not an expert annotator, answered every clip. The official labels were not changed.

| Category (`review_summary.csv`) | Bird call | Not a bird | Unsure |
|---|---|---|---|
| Matched detections | 12 | 2 | 6 |
| False positives | 11 | 5 | 4 |
| Missed calls | 4 | 10 | 6 |

Likely causes (`review_causes.csv`), assigned by looking at spectrograms with the category known, so they are tentative:

| Category | Likely cause | Clips | Examples |
|---|---|---|---|
| False positive | Insect-like repeated pulses or tones | 11 | clip_30, clip_26, clip_34 |
| False positive | Nothing clear | 7 | clip_41, clip_53 |
| False positive | Short noise burst | 2 | clip_11, clip_25 |
| Missed | Faint call | 13 | clip_43, clip_54 |
| Missed | Low-pitched call, about 1-3 kHz | 5 | clip_44, clip_27 |
| Missed | Among insect sound | 1 | clip_51 |
| Missed | Other: strong sweeps above 10 kHz | 1 | clip_35 |

No clear wind, rain or overlapping-call cases were seen in this sample.

**Do not read the 11 "bird call" answers as 11 unannotated birds.** Nine of them show insect-like patterns. The listener also gave "bird call" about as often to false positives (11) as to matched detections (12), so these answers cannot show how many calls the annotators missed.

## Threshold

`scripts/05c_threshold_analysis.py` compared thresholds, merge gaps and minimum window counts on validation blocks only (`threshold_sweep_val.csv`, `threshold_sweep_val.png`). Values above 0.95 were added because scores were still rising there. Matching tolerance is 0.5 s. The range is a 95% interval from resampling the 14 validation blocks.

| Setting | Precision | Recall | F1 | F1 range | False alarms per hour |
|---|---|---|---|---|---|
| 0.5, touching windows merged (before) | 0.335 | 0.822 | 0.477 | 0.327-0.602 | 310 |
| 0.95, at least 2 windows | 0.817 | 0.715 | 0.762 | 0.711-0.799 | 30 |
| **0.99 (chosen)** | 0.772 | 0.800 | 0.786 | 0.736-0.817 | 45 |
| 0.995 | 0.830 | 0.757 | 0.792 | 0.757-0.815 | 30 |

All but the first merge consecutive windows only. 0.995 has a slightly higher F1, but the difference is small beside the ranges, and 0.99 keeps more calls. The user approved 0.99 on 30 December 2026.

## Result after the change (`outputs/detection/event_metrics.csv`)

| Split | Precision | Recall | F1 | False alarms per hour | Calls inside an interval |
|---|---|---|---|---|---|
| Train | 0.749 | 0.613 | 0.674 | 62 | 93.7% |
| Validation | 0.772 | 0.800 | 0.786 | 45 | 86.1% |
| **Test** | **0.776** | **0.733** | **0.754** | **50** | **82.8%** |

There are now 2,545 candidate intervals instead of 5,568; the median length is still 1.5 s. The test blocks played no part in the choice. They had also been scored at 0.5 in Phase 4 (F1 0.474). Do not change the setting because of test results.

The earlier results are kept in `outputs/detection/threshold_0.5/`.

## Known failures

- **Insects early in the night.** 60 of 79 candidates in the first hour still match no annotated call (`detections_per_hour.csv`).
- **Faint and low-pitched calls** are missed.
- **Dense calling is undercounted.** One interval matches one call. In the last hour there are 584 candidates for 1,162 annotated calls.
- **Probabilities are overconfident.** 0.99 is an operating point, not a 99% chance of a call.
- **Validation scores are slightly optimistic,** because the setting was chosen on the same blocks.
- **Later sensitivity checks** cannot go 0.1 above this threshold. Phase 8 should use neighbouring values such as 0.98 and 0.995.

The review pack was built from the 0.5 candidates (`outputs/review/config_used.yaml`). Running the pack script now would choose different clips.
