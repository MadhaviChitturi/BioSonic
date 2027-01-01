# Data notes: BirdVox-full-night, Unit 01

Source: Zenodo record 1205569, version 3.0, CC BY 4.0. Results come from `scripts/01_check_data.py` and `scripts/01b_explore_data.py`; the files are in `outputs/eda/`.

## Basic checks (`data_check.json`)

All 11 checks pass: MD5 checksums, 24,000 Hz, mono, 39,285.097 s, and 2,926 annotations with no missing, duplicate or out-of-range values.

## Start time

**Conclusion: the published start time is 4 hours too late if read as UTC. Unit 01 most likely ran from about 19:31 to 06:26 local time (EDT) on 23-24 September 2015.**

Known:

- The start-time CSV gives 1443065462. Read as UTC, that is 23:31:02 EDT, and the recording would end at 10:25:47 EDT, well after sunrise.
- The README calls these values "UTC timestamps" and says nothing about a correction.
- Figure 5 of the dataset paper (Lostanlen et al., 2018) shows calls by *local time* from about 20:00 to 06:30, with the largest rise at the end. Unit 01 has the same final rise. This contradicts the uncorrected reading.
- Moving the start 4 hours earlier gives 19:31:02 to 06:25:47 EDT. Calculated civil dusk and dawn at the recorder's published position are about 19:32 and 06:26 EDT.
- 4 hours is exactly the difference between EDT and UTC, so a timezone conversion applied twice would explain it.

Unknown:

- The cause has not been confirmed by the dataset authors.
- Unit 10 has a later start value than the other units. Its timing was not investigated.

Use elapsed time as the main axis. Clock time may be shown as "estimated local time (start time corrected by 4 hours)".

## Annotated frequencies are wrong for much of the night

Annotated frequencies were compared with the strongest brief sound within 0.25 s of each annotation, using clear calls only (`annotation_vs_audio_summary.csv`, `annotation_frequency_error.png`).

| Hours | Clear calls | Median annotated minus measured | Times within 0.1 s |
|---|---|---|---|
| 0-2 | 88 | +25 Hz | 93% |
| 2-4 | 164 | +912 Hz | 97% |
| 4-6 | 309 | -21 Hz | 99% |
| 6-8 | 315 | +1,254 Hz | 97% |
| 8-10 | 554 | +1,438 Hz | 97% |
| 10-10.9 | 992 | +1,141 Hz | 87% |

- The annotated **times are reliable**, so detection training is not affected.
- The annotated **frequencies are not reliable** outside hours 0-2 and 4-6. The changes near hours 4 and 6 are abrupt, which suggests a difference in how sections were annotated. The cause is unknown.
- For any frequency-based check, such as thrushes against warblers and sparrows, use `measured_freq_hz` from `annotation_vs_audio.csv`. It is an automatic estimate and can pick another sound when calls overlap or are faint.
- The annotation file is left unchanged.

## Search for recorder alarms and other device sounds

No suspects were found in the annotations, and nothing was removed.

- **Same frequency:** none stands out once the annotation grid (46.875 Hz steps) is taken into account.
- **Regular intervals:** the strongest is 573 s, with 48 pairs against 26.6 expected. Random shuffles produce larger excesses, so this is consistent with chance.
- **30-second "pops":** the paper reports hardware pops exactly 30 s apart. None were found in Unit 01: the repetition score at 30 s is 1.2, against 40.6 when weak artificial pops are added as a test. This applies to Unit 01 only.

The authors also state that bird chatter and non-passerine sounds (such as geese, dogs and speech) were not annotated. Background clips can therefore contain other animal sounds.

## Points for later phases

- **Calls are uneven:** 1,162 of 2,926 (40%) come after hour 10.
- **Calls are often close together:** 687 gaps are under 1 s, so a 1 s clip can contain several calls and merged intervals will undercount.
- **Noise changes through the night:** the 2-10 kHz background is roughly 10 dB higher at the start than mid-recording, with short bursts near 2.0 h and 7.5 h whose source was not identified (`sound_level.png`).
- **PCEN start-up:** with librosa's default starting state, each 1 s clip begins with a bright band of about 0.2 s that hides quiet calls. Phase 2 must set the starting state deliberately. The plots here start from the clip's mean level, for viewing only.
