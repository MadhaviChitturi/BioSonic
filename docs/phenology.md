# Candidate call activity through the night (Phase 8)

This describes **candidate calls** found by the detector in one recording (Unit 01, one night). It says nothing about how many birds there were or how strong migration was.

Made by `scripts/08_phenology.py`; all files are in `outputs/phenology/`. Times are elapsed recording time. Clock times are an estimate: the published start time is corrected by 4 hours (see `data_notes.md`).

## Main findings

- 2,545 candidate calls in 10.9 hours, 233 per hour on average. There are 2,926 annotated calls (268 per hour).
- **Activity is highest near the end of the recording.** The busiest bin starts at 10.5 hours (about 06:00) with 5, 10 and 30 minute bins (the 5 minute peak starts at 10.58 hours), at all three thresholds tried. The annotated calls peak there too.
- **That peak lies in time used for training**, so the detector probably looks better there than it would on new audio.
- **The detector counts far too few calls in that period** (see below). The true rise is much steeper than the candidate curve shows.

## Counts by hour (`activity_hourly.csv`)

| Hour | Candidates per hour | Annotated calls per hour |
|---|---|---|
| 0 | 79 | 28 |
| 1 | 98 | 61 |
| 2 | 97 | 58 |
| 3 | 198 | 134 |
| 4 | 201 | 150 |
| 5 | 229 | 209 |
| 6 | 194 | 200 |
| 7 | 220 | 220 |
| 8 | 300 | 308 |
| 9 | 345 | 396 |
| 10 (54.75 minutes) | 640 | 1,273 |

Early in the night there are more candidates than annotated calls, so many of those candidates are false alarms.

## Undercount at the end

| | Before hour 10 | Hour 10 |
|---|---|---|
| Annotated calls that fall inside a candidate | 87.8% | 95.6% |
| Candidates holding two or more annotated calls | 6.2% | 31.5% |
| Calls per candidate, for candidates holding a call | 1.10 | 2.12 |

In the final hour there are 584 candidates for 1,162 annotated calls. Most calls are still inside a candidate, so the shortfall is mainly **several close calls being merged into one candidate**, not calls being missed.

## High and low periods

Rule: a bin is **high** if its rate is at least 1.5 times the whole-night rate, and **low** if it is at most 0.5 times. With 10 minute bins at threshold 0.99:

- **High:** the bins starting at 7.5, 8.67, 8.83, 9.33, 9.83, 10.0, 10.33, 10.5, 10.67 and 10.83 hours.
- **Low:** most of the first 2.8 hours, and the bin starting at 6.0 hours.

Lists for each bin width are in `phenology_summary.json`.

## Does the pattern hold? (`sensitivity.csv`, `thresholds.png`)

The chosen threshold is 0.99. A threshold 0.1 higher is over 1 and impossible, so 0.999 was used; 0.89 is 0.1 lower.

| Threshold | Candidates | Rank correlation with annotated counts (5 / 10 / 30 min) | High bins (10 min) | Low bins (10 min) |
|---|---|---|---|---|
| 0.89 | 4,094 | 0.37 / 0.33 / 0.26 | 6 | 2 |
| 0.99 | 2,545 | 0.93 / 0.96 / 0.96 | 10 | 16 |
| 0.999 | 1,569 | 0.95 / 0.96 / 0.96 | 10 | 21 |

- **The final peak holds** at every bin width and threshold.
- **The quiet start does not.** At 0.89 there are many candidates in the first hours, where there are few annotated calls, and the curve no longer follows the annotated one well.
- The threshold was chosen in Phase 5b, so agreement at 0.99 is partly to be expected.

## Training time

Shaded areas in the plots are blocks used for training. The file column `training_share` gives the share of each bin used for training.

## Background noise (`noise.csv`, `noise.png`)

Rank correlation over 10 minute bins between the 2-10 kHz background level and:

| | Correlation |
|---|---|
| Candidates per hour | -0.50 |
| Annotated calls per hour | -0.55 |
| Candidates per annotated call | +0.51 |

**Activity peaks do not follow noise.** The loudest background is at the start, when activity is low. Noise and time of night change together, so these figures cannot show that noise causes anything.

## Predicted groups and species (predicted, unverified)

**93.2% of candidates are "uncertain".** The rest: 54 thrush, 5 sparrow, 0 warbler, 113 other. Plots: `predicted_groups.png`, `predicted_species.png`.

- The five most common predictions are Gray-cheeked Thrush (36), Great Crested Flycatcher (22), Blue Jay (19), Swainson's Thrush (17) and Horned Lark (13).
- These counts are too few and unchecked to describe when any species or group was active. For example, 18 of the 19 Blue Jay predictions fall in the last 25 minutes, and nothing here shows they are correct.
- No warbler predictions does not mean no warblers called.

## Limits

- One recorder, one night.
- Candidates include false alarms and merge close calls.
- 5 minute bins are noisy; the final bin of each width is shorter, so compare rates, not counts.
