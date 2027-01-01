# BioSonic MigrantWatch: Prompt Book

Prompts for building the project with Claude Code, one phase at a time.

## How to use this book

1. Run the prompts in order. Copy everything inside a grey box and paste it as one message.
2. Prompt 0 saves the project rules to `CLAUDE.md`, which Claude Code reads automatically. You never need to repeat them.
3. After each phase, do the **Check before moving on** step. If it fails, use the repair prompts at the end.
4. Commit to GitHub yourself after each phase you are happy with. The rules forbid Claude from committing or pushing.
5. A new session per phase works well, because everything a later phase needs is saved to files.

## The idea in short

Long night recording → find short moments that sound like bird flight calls → suggest a species for each → show how activity changes through the night.

| Step | Method | Output |
|---|---|---|
| Features | 1 s clips, 24 kHz, 128 Mel bands, PCEN | arrays of shape (N, 1, 128, 94) |
| Detection | CRNN (CNN + bidirectional GRU), call vs background | probability per window |
| Candidates | 1 s window, 0.5 s hop, threshold, merge | candidate intervals CSV |
| Classification | Pretrained AST | tentative species + confidence |
| Taxonomy | Model code → scientific and common name | mapping table |
| Phenology | Counts per time bin | plots and summary tables |
| Integration | Join everything by `candidate_id` | final CSV |

**What it can't claim:** BirdVox has no species labels, so species outputs are predictions with no accuracy figure. Detection counts are not bird counts.

## Facts already checked (28 December 2026)

| Item | Finding |
|---|---|
| Unit 01 audio | In your Downloads folder. MD5 matches Zenodo. Mono, 16-bit, 24 kHz, 39,285 s (about 10.9 h) |
| Unit 01 annotations | 2,926 calls. **The CSV was not found in Downloads**; it is a 47 KB file on Zenodo |
| Your Colab work | No notebook, checkpoint or arrays found on this PC |
| This PC | 8 CPU threads, 7.4 GB RAM, no NVIDIA GPU found, Python 3.14 |
| Dataset licence | CC BY 4.0, version 3.0 |
| Suggested AST | `DBD-research-group/AST-BirdSet-XCL`: 9,736 bird classes using eBird codes, 375 MB. Its model card is blank and states no licence |

**Two findings that affect your results**

1. **Calls are very uneven.** About 40% (1,162 of 2,926) fall in the last 55 minutes. This probably explains why your chronological split was so imbalanced. The prompts use a *time-block split*, which keeps both classes in every set and reduces the leakage of a random split.
2. **The published start time looks wrong.** Read as UTC, it means 23:31 to 10:26 local time, well past sunrise. A 4-hour offset (19:31 to 06:26) would fit a night recording ending near dawn. Phase 1 found strong evidence for this 4-hour error (see `docs/data_notes.md`). Plots still use elapsed time first.

## Phase map

| Prompt | Phase | Guide phase |
|---|---|---|
| 0 | Rules and setup | - |
| 1 | Data check and exploration | A |
| 2 | Clips and PCEN features | A |
| 3 | CRNN training and evaluation | A |
| 4 | Night-long candidate detection | A |
| 5a, 5b | Listening review and threshold | B |
| 6a, 6b | AST species classification | C |
| 7 | Taxonomy mapping | D |
| 8 | Phenology analysis | E |
| 9 | Integration | F |
| 10 | Documentation and final audit | G |
| 11 | Optional: test on another unit | extra |

---

## Prompt 0: Rules and setup

**Before you start:** if you can, download your Colab notebook and `crnn_birdvox_unit01.pth` from Drive into `BioSonic/legacy/`. This is optional.

```text
Set up the BioSonic MigrantWatch project in this folder. Do only the setup in this phase, no pipeline code.

Read PROMPT_BOOK.md and C:\Users\ADMIN\Downloads\BioSonic_MigrantWatch_Project_Guide.pdf first.

1. Create CLAUDE.md containing these standing rules:
   - Never run git commit or git push. I do that manually.
   - Work only on the phase I ask for, then stop.
   - Never invent or estimate a result. Every number in a report must come from a file produced by code. Write "not measured" if it is missing.
   - Species outputs are "predicted" or "tentative". Never report species accuracy on BirdVox.
   - Detections are "candidate calls", never bird counts or confirmed migration.
   - All settings live in configs/config.yaml. Training and inference must call the same feature function.
   - The PC has about 7 GB RAM and no GPU. Never load the full recording into memory; read it in chunks.
   - Fix random seeds. Save the config used beside each result.
   - Ask before downloading anything, stating file, source and size.
   - Reusable code goes in src/biosonic/, runnable steps in scripts/, tests in tests/.
2. Create the folders src/biosonic, scripts, notebooks, configs, tests, data/raw, data/processed, models, outputs and docs.
3. Create .gitignore excluding .venv, data, legacy, audio files, .npy, .pth, model weights and caches. Small CSVs and plots in outputs/ should stay trackable.
4. A partly installed .venv exists from an interrupted install. Tell me before replacing it. Check that PyTorch, librosa and transformers support my Python version; if not, tell me which version to install.
5. Install CPU PyTorch, torchaudio, librosa, soundfile, numpy, pandas, matplotlib, scikit-learn, pyyaml, transformers and pytest. Write the exact working versions to requirements.txt.
6. Create configs/config.yaml with paths and these settings: 24000 Hz, mono, 1.0 s clips, 128 Mel bands, FFT 1024, hop 256, inference hop 0.5 s, threshold 0.5, seed 42.
7. If legacy/ contains my notebook, list its PCEN parameters, model layers and training settings in docs/legacy_notes.md.

Finish by importing every package and showing me the versions and folder tree.
```

**Check before moving on:** all packages import, and `CLAUDE.md` contains the no-commit rule.

---

## Prompt 1: Data check and exploration

```text
Phase 1: verify and explore the Unit 01 data. Do not create training clips yet.

Audio: C:\Users\ADMIN\Downloads\BirdVox-full-night_flac-audio_unit01.flac. Reference it by path in the config; do not copy or move it.
You may download these small files from Zenodo record 1205569 into data/raw: the unit01 annotation CSV (47 KB), the UTC start times CSV, the GPS CSV and README.md (each under 10 KB).

1. Write src/biosonic/data.py: read any time range of the FLAC without loading the whole file, and load annotations. CSV values and column names may contain extra spaces.
2. Write scripts/01_check_data.py to verify MD5 checksums against Zenodo, sample rate, channels, duration, annotation count, missing values, duplicates and out-of-range times.
3. Save plots to outputs/eda: calls per 10 minutes, call frequency histogram, gaps between consecutive calls, and waveform, Mel and PCEN views of 6 calls and 6 background moments.
4. Look for possible non-bird events such as recorder alarms: repeated calls at nearly identical frequency or at regular intervals. List suspects; do not delete anything.
5. Check the start time. Read as UTC it gives about 23:31 to 10:26 local time, which looks wrong for a night recording. Look for evidence in the dataset README and paper, and write what is known and unknown in docs/data_notes.md.

Add tests for the chunk reader and annotation loader. Finish with a short summary of what you found.
```

**Check before moving on:** 2,926 annotations, 39,285 s, checksums pass. Look at the PCEN plots: calls should be visible as short bright marks.

---

## Prompt 2: Clips and PCEN features

```text
Phase 2: build the labelled clip dataset. Do not train a model yet.

1. Write src/biosonic/features.py with one function that turns a 1 s, 24 kHz clip into a PCEN Mel feature of shape (128, 94). Put every PCEN parameter in the config. If docs/legacy_notes.md has my original parameters, use them; otherwise use documented librosa settings, including the input scaling librosa recommends for float audio, and record the choice. Fix the PCEN start-up band described in docs/data_notes.md.
2. Positive clips: 1 s centred on each annotation, skipping clips outside the recording. Report how many are skipped.
3. Background clips: centres at least 2 s from every annotation, with no overlap between background clips. Use a configurable ratio, default 1:1. Spread them across the night so the model cannot use time of night as a shortcut. If the busy final hour has too few, report it instead of relaxing the 2 s rule.
4. Split by time blocks, not randomly:
   - Divide the night into 10-minute blocks.
   - Assign whole blocks to train, validation and test, about 70/15/15 by number of calls.
   - Include quiet and busy periods in each set.
   - Drop clips within 2 s of a boundary between different sets.
   Save the block assignment to outputs/split_blocks.csv.
5. Save features as float32 .npy files in data/processed, plus a clips CSV with clip_id, centre time, label, block and split.
6. Test: feature shape, no NaN or infinite values, the 2 s rule, no block in two splits, and identical features for the same clip read at different times.

Finish with a table of positive and background counts per split.
```

**Check before moving on:** every split has a healthy number of both classes, and all tests pass.

---

## Prompt 3: CRNN training and evaluation

```text
Phase 3: train and evaluate the CRNN detector.

1. Write src/biosonic/model.py: input (N, 1, 128, 94), convolution blocks with batch norm and pooling, a bidirectional GRU over time, and a 2-class output. If docs/legacy_notes.md describes my original architecture, match it. Keep it small enough for CPU training.
2. Write scripts/03_train.py: class-weighted cross-entropy, 15 epochs, fixed seed, best checkpoint chosen by validation loss. Save the checkpoint with its config to models/crnn_birdvox_unit01.pth, and save per-epoch history as CSV.
3. First check the model can overfit about 32 clips. Then time one epoch and tell me the expected total. If it is over an hour, stop and give me a Colab GPU option.
4. Add a simple baseline, such as logistic regression on band-averaged features, so we know whether the CRNN is worth it.
5. Write scripts/04_evaluate.py. For validation and test report precision, recall, F1, average precision, confusion matrix and class counts. Save to outputs/detection/.
6. Test-set rule: evaluate the test set once, after choices are final. Do not tune on it.
7. Save plots of the learning curves, precision-recall curve, and the 12 most confident false positives and false negatives.

Finish with the measured metrics, CRNN beside baseline. Say plainly if results are weak or overfitted.
```

**Check before moving on:** the CRNN beats the baseline, and training and validation loss don't drift far apart. Results may be lower than your old random split. That is expected and more honest.

---

## Prompt 4: Night-long candidate detection

```text
Phase 4: run the detector over the full Unit 01 recording.

1. Write src/biosonic/detect.py and scripts/05_detect.py. Slide a 1 s window with a 0.5 s hop, reading in chunks. Chunk edges must not lose or duplicate windows. Use the same feature function as training.
2. Save the probability of every window, not just those above threshold, so thresholds can change without rerunning the model.
3. Test on 5 minutes first and estimate the full run time.
4. Apply threshold 0.5 and merge overlapping or adjacent windows. Save outputs/detection/unit01_candidate_detections.csv and unit01_merged_candidate_intervals.csv with candidate_id, start, end, duration, max probability, mean probability, peak time, window count and split.
5. Event-level evaluation against annotations:
   - Match one-to-one between interval peak time and annotated time, primary tolerance 0.5 s, and also report 0.25 s and 1.0 s.
   - Report precision, recall and F1 separately for train, validation and test blocks.
   - Also report the share of annotated calls that fall inside any interval, because one merged interval can contain several calls.
   - Report false alarms per hour.
6. Test merging, matching and chunk edges with small made-up examples.

Do not change the threshold yet. Finish with the event metrics and the number and typical length of intervals.
```

**Check before moving on:** compare event-level with clip-level scores. A large drop in precision is common, because a full night holds far more background than the balanced clips.

---

## Prompt 5a: Listening review pack

```text
Phase 5a: prepare a listening review so I can judge detections by ear.

1. Using validation blocks only, pick a seeded sample of about 60 clips: 20 matched detections, 20 false positives and 20 missed calls. Spread them over the night and over probability.
2. Export 3 s WAV files centred on each event, with volume normalised for listening only.
3. Build one offline HTML page, outputs/review/review.html, with a player and spectrogram for each clip. Shuffle the order and hide the category so I am not biased.
4. Give each clip these choices: bird call, not a bird, unsure, plus a notes box. Add a button that downloads my answers as review_answers.csv.
5. Keep the hidden categories in a separate key file.

Open the page and check that audio, spectrograms and the download button work. Then tell me how to do the review and stop.
```

**Your part:** use headphones, review the clips, and put `review_answers.csv` in `outputs/review/`.

## Prompt 5b: Threshold and error analysis

```text
Phase 5b: my answers are in outputs/review/review_answers.csv. Analyse them and choose the threshold.

1. Join my answers with the hidden key. Summarise real errors, false positives that sounded like unannotated calls, and missed calls I could not hear. I am not an expert annotator, so do not change the official labels.
2. Group the errors by likely cause: insects, wind or rain, noise, faint calls, overlapping calls.
3. Using validation blocks only, plot event precision, recall and F1 for thresholds from 0.1 to 0.95. Compare a few merge gaps and minimum numbers of windows.
4. Recommend one setting and explain the trade-off. Show the alternatives and wait for my approval.
5. After I approve: update the config, regenerate the candidate CSVs, and report test-block results once.
6. Write docs/detection_review.md with the method, examples, threshold reason and known failures.
```

**Check before moving on:** you can explain in one sentence why this threshold was chosen.

---

## Prompt 6a: AST classifier trial

```text
Phase 6a: set up the species classifier and test it on a small sample only.

Model: DBD-research-group/AST-BirdSet-XCL on Hugging Face. You may download it (375 MB). Pin the exact revision in the config. Its model card is blank and gives no licence, so record that in docs/classifier_notes.md.

There is no preprocessor file. Do not use the default ASTFeatureExtractor. Reproduce the training preprocessing from the DBD-research-group/BirdSet repository, checking each of these against its current code:
   - 5 s of audio at 32 kHz, resampled from 24 kHz
   - waveform normalised to zero mean and unit variance
   - power spectrogram with FFT 1024 and hop 320, then 128 Mel bands
   - power to dB using BirdSet's own PowerToDB settings
   - padded on the right to 1024 frames with -80, then normalised with mean -4.268 and std 4.569
   - model input shape (batch, 1024, 128)
   - multi-label output, so use sigmoid, not softmax

1. Write src/biosonic/classify.py. Take 5 s of real audio centred on the candidate peak. For intervals over 5 s, use several windows and keep the maximum score per class.
2. Sanity check: ask me for 2 or 3 clearly labelled recordings of common North American birds, or propose openly licensed ones for me to approve. If the model fails on these, the preprocessing is probably wrong: stop and investigate.
3. Run 30 candidates and 10 background clips. Show the top 5 labels and scores for each. Report how often background gets a confident bird label.
4. Check how many top predictions are plausible near Ithaca, New York in late September.
5. Measure time per clip and estimate the full run on this PC and on Colab.

Discuss the main weakness: the model learned mostly from longer song and call recordings, while flight calls are very short. Recommend whether to continue, then stop.
```

**Check before moving on:** the known recordings are identified correctly. If they aren't, don't run 6b.

## Prompt 6b: Classify all candidates

```text
Phase 6b: classify every merged candidate interval.

1. Write scripts/06_classify.py. Process in batches, save progress and resume after interruption.
2. Save the original top 5 labels and scores for each candidate, plus model name, revision and preprocessing version.
3. Create two views, clearly separated:
   - raw: all 9,736 classes
   - regional: limited to a documented list of species expected near Ithaca in September. Tell me the source of the list and let me approve it first.
4. Mark results as "uncertain" below a confidence cut-off. Suggest a value from the background-clip scores in phase 6a and call it a heuristic, not a calibrated probability.
5. Plot the confidence distribution and most common predictions, titled "Predicted (unverified)".
6. As a rough plausibility check, compare the measured call frequency (measured_freq_hz in outputs/eda/annotation_vs_audio.csv, because the annotated frequencies are unreliable) with predicted groups. The dataset authors say thrushes can be separated from warblers and sparrows by centre frequency. This is not species validation.

If the full run is too slow here, give me a Colab notebook that does the same job. Finish with the count and share marked uncertain. Do not report accuracy.
```

**Check before moving on:** every candidate has a row, and "uncertain" is used honestly, even if it covers most of them.

---

## Prompt 7: Taxonomy mapping

```text
Phase 7: map model labels to standard bird names.

1. The model labels are eBird species codes. Propose an official eBird/Clements taxonomy file with its source, version and size, and ask before downloading.
2. Write src/biosonic/taxonomy.py and create outputs/taxonomy/taxonomy_mapping.csv with original label, scientific name, common name, family, order, mapping status and taxonomy version. Cover every class in the model.
3. Status must be mapped, changed code, ambiguous or unmapped. Never force a match or guess a name.
4. Add a group column for thrush, warbler, sparrow and other, based on family.
5. Always keep the original label beside the mapped name.
6. Test that no label is lost, there are no duplicates, and a few known species map correctly.

Finish with the count for each status and the full list of unmapped labels that appear in our predictions.
```

**Check before moving on:** no labels disappeared, and unmapped ones are still listed.

---

## Prompt 8: Phenology analysis

```text
Phase 8: analyse how call activity changes through the night.

1. Write src/biosonic/phenology.py and scripts/08_phenology.py. Count candidates by peak time in 5, 10 and 30 minute bins. Save one summary CSV per width. Handle the shorter final bin by also giving calls per hour.
2. Use elapsed recording time as the main axis. You may add estimated local time using the 4-hour correction in docs/data_notes.md, labelled as an estimate.
3. Plot total activity for each bin width, with annotated calls on the same chart for comparison. Merged intervals can hide several calls in busy periods, so show whether the detector undercounts the final hour.
4. Mark which periods were used for training, because detections there look better than they really are.
5. Plot predicted activity for species groups and the most common predicted species. Title these "Predicted, unverified" and include the uncertain share.
6. Identify high and low activity periods with a stated rule. Check whether the pattern holds across bin widths and thresholds of 0.1 above and below the chosen one.
7. Plot background noise level through the night and check whether activity peaks follow noise.

Write docs/phenology.md in plain language. Describe candidate call activity only, not bird numbers or migration intensity.
```

**Check before moving on:** the main peak appears at every bin width and roughly follows the annotated curve.

---

## Prompt 9: Integration

```text
Phase 9: combine everything into one reproducible pipeline.

1. Write scripts/09_integrate.py to create outputs/final/unit01_integrated_results.csv, one row per candidate, with: candidate_id, start_time_seconds, end_time_seconds, duration_seconds, detection_probability (maximum window probability), predicted_label, scientific_name, common_name, classification_confidence, model_version, review_status. Also include the split and taxonomy status.
2. Fill review_status from my listening review where available, otherwise "unreviewed".
3. Create a data dictionary explaining each column.
4. Create run_pipeline.py with options to run all steps, one step, or a short 10-minute demo. Skip finished steps unless forced, and stop clearly on missing files.
5. Validate: unique IDs, no lost or duplicated candidates, start before end, probabilities between 0 and 1, and counts matching the detection and phenology files.
6. Run the demo from start to finish, then run all tests.

Finish with the row count, validation results and 5 example rows.
```

**Check before moving on:** the demo runs with one command, and row counts match across files.

---

## Prompt 10: Documentation and final audit

```text
Phase 10: prepare the project for submission. Do not commit or push; I will do it.

1. Write README.md: summary, pipeline diagram, setup, dataset download steps with checksums, how to run, measured results, limitations, licence and citations. Every number must come from a file in outputs/.
2. Write docs/report.md covering problem, data, method, results, error analysis, limitations and future work. Include all limitations from section 12 of the project guide, the start-time uncertainty, and the gap between the AST training audio and flight calls.
3. Create clean notebooks for exploration, training, detection, and classification with phenology. They should call src/ code instead of copying it, and also work in Colab.
4. Check every item in section 14 of the project guide. Show a table with done, partial or missing, and the file that proves it.
5. Audit: compare every number in the README and report with its source file, look for wording that claims species accuracy or bird counts, check links, and run all tests.
6. List files that should not go to GitHub because of size, licence or privacy, including personal paths such as C:\Users\...

Finish with the checklist, remaining gaps, and the git commands I can run myself.
```

**Check before moving on:** follow the README from the start as if you were someone else.

---

## Prompt 11 (optional): Test on another unit

This is the most valuable extra, because Unit 01 alone can't show whether the detector works elsewhere. All six units recorded the same night, so this tests new sensors and locations, not new nights.

```text
Phase 11: test the finished detector on Unit 10 without retraining or changing the threshold.

You may download the Unit 10 audio (665 MB) and annotations (0.1 MB) from Zenodo record 1205569 and verify their checksums.

1. Run detection and event-level evaluation exactly as for Unit 01.
2. Compare with the Unit 01 test-block results in one table.
3. Explain any drop using noise level, call frequency and example errors.
4. Add the result to the README and report, whether it is good or bad.

Do not tune anything on Unit 10.
```

---

## Repair prompts

**Something failed**

```text
This step failed: [paste the error or describe the problem].
Find the root cause before changing code. Explain it simply, make the smallest fix, add a test that would have caught it, and rerun the failed step. Do not hide the error or loosen a check.
```

**Results look too good or too bad**

```text
These results look suspicious: [paste numbers].
Check for data leakage, wrong labels, different preprocessing in training and inference, class imbalance and metric mistakes. Show evidence for each. Do not change the model until we know the cause.
```

**Starting a new session**

```text
Read CLAUDE.md and PROMPT_BOOK.md, then look at the files in this project. Tell me which phases are complete, what evidence supports that, and what comes next. Do not change anything.
```

**Preparing for a viva or presentation**

```text
Explain [topic, for example PCEN or the time-block split] as used in this project: a simple explanation, why we chose it, where it is in the code, its weakness, and 5 likely examiner questions with answers based on our real results.
```
