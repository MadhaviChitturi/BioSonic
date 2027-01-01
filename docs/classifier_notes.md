# Species classifier trial (Phase 6a)

**Result: technically working, but not usable for species on this recording as it stands.** Only 2 of 30 top predictions are species expected near Ithaca in late September. All species outputs are tentative, and BirdVox has no species labels to check them against.

## Model

- `DBD-research-group/AST-BirdSet-XCL` on Hugging Face, revision `0424378a3439af32af24f9a208f015b9e3f3bcb5`, 374,731,832 bytes. The SHA-256 is pinned in `configs/config.yaml` and checked at every load.
- 9,736 classes labelled with eBird codes.
- **The model card is blank and states no licence.** The weights must not be redistributed with this project. The BirdSet code repository has its own licence file, which does not settle the licence of the weights.

## Preprocessing

`src/biosonic/classify.py` follows the BirdSet repository at commit `86a0777cae76f26d278391e63a6ae4da1bdec772`. The default `ASTFeatureExtractor` is not used.

| Step | Setting | Checked in |
|---|---|---|
| Audio | 5 s, resampled from 24 to 32 kHz | `event_decoding.py`, `ast.yaml` |
| Waveform | zero mean, unit variance | `transforms.py` (`instance_normalization`) |
| Spectrogram | power, FFT 1024, hop 320 | `spectrogram_conversion.yaml` |
| Mel | 128 bands | `melscale_conversion.yaml` |
| dB | reference 1, floor 1e-10, range 80 dB | `augmentations.py` (`PowerToDB`) |
| Length | padded on the right to 1024 frames with -80 | `resize.py`, `XCL/ast.yaml` |
| Normalisation | mean -4.268, std 4.569 | `preprocessing/default.yaml` |
| Output | sigmoid per class (multi-label) | `XCL/ast.yaml` |

- **One deliberate difference:** BirdSet applies the 80 dB range to the loudest value in a whole batch. Here each window is processed alone, so a score never depends on its neighbours.
- **Resampler:** BirdSet resamples with librosa; this uses torchaudio.
- **No sound above 12 kHz:** the recording is sampled at 24 kHz, so the top Mel bands are empty. The training audio could contain sound there.
- **Long intervals:** a candidate over 5 s is covered by several windows, and the highest score per class is kept.

## Known birds (`outputs/classification/known_birds.csv`)

Wikimedia Commons, recordist Jonathon Jongsma, CC BY-SA 3.0. They come from xeno-canto, which the model was probably trained on, so this tests the preprocessing and not accuracy.

| Recording | Rank of the true species, by 5 s window | Result |
|---|---|---|
| Northern Cardinal, call, XC112830 | 1, 1, 1, 1 | Pass |
| Swainson's Thrush, call, XC142660 | 1, 2 | Mostly correct; poor-quality recording |
| American Robin, XC112597 | 152, 7 | **Fail** |

**Robin failure.** The file decodes correctly and holds only faint, very short notes at about 6-9 kHz, with no song. Other window positions and removing sound below 1 kHz did not help. A preprocessing fault is unlikely, because the cardinal is first of 9,736 classes in every window. The likely reason is that the notes are short and thin, which is also true of flight calls. The robin has not been tested with a normal song recording.

## Sample of the recording (`trial_predictions.csv`, `trial_summary.json`)

30 candidates and 10 background clips, chosen with a fixed seed and spread over the night.

| | Candidates (30) | Background (10) |
|---|---|---|
| Median top score | 0.076 | 0.020 |
| Highest top score | 0.911 | 0.028 |
| Top score at least 0.1 | 30% | 0% |
| Top score at least 0.5 | 3% | 0% |

- **Background never gets a confident label.** Ten clips are too few to set a final cut-off.
- **Candidates score higher than background,** so the model reacts to them, but most scores are low.
- **Plausibility: 2 of 30 top predictions** (`trial_plausibility.csv`): White-throated Sparrow (0.112) and Blue Jay (0.911). Most others are Eurasian species such as Water Rail and Eurasian Oystercatcher. This was judged from general knowledge without an official list, so it is rough; Phase 7 will map the codes properly.

## Run time

- This PC: 5.2 s per window, about 3.7 hours for all 2,545 candidates (2,568 windows).
- Colab: not measured. A GPU should be much faster.

## Main weakness

The model learned mostly from longer songs and calls recorded near the bird. Flight calls last a fraction of a second, so nearly all of a 5 s window is background. The model also covers the whole world with nothing to tell it where the recording was made. The many Eurasian predictions may reflect which species have night flight calls among the training recordings, but this was not tested.

## Recommendation

1. **Do not treat this model's species names as results.** A list of local species would remove impossible names, but it would not make the remaining low scores reliable.
2. **Preferred:** before Phase 6b, look into a classifier made for North American night flight calls, such as Nighthawk or BirdVoxClassify. Their licence, species list and support for this Python version have not been checked.
3. **Alternative:** run Phase 6b as planned and accept that most candidates will probably be marked "uncertain". That is an honest result and still completes the pipeline.

## Alternatives checked (30 December 2026, before installing)

| | Nighthawk 0.3.1 | BirdVoxClassify 0.3.1 | AST (current) |
|---|---|---|---|
| Made for night flight calls | Yes, the Americas, best covered in eastern North America | Yes | No |
| Classes | 82 species, 17 groups, 18 families, 4 orders | Fewer; the paper gives 14 species for the related BirdVoxDetect | 9,736 species worldwide |
| Input | 1 s, 22,050 Hz | Short clips, PCEN | 5 s, 32 kHz |
| Licence | CC BY-NC 4.0 | MIT | Not stated |
| Python | 3.10 only, TensorFlow 2.12 | 3.6-3.8 | Works here |
| Last package release | April 2025 | July 2021 | December 2024 |

Sources: the projects' GitHub and PyPI pages, and Van Doren et al., "Nighthawk: acoustic monitoring of nocturnal bird migration in the Americas" (bioRxiv 2023.05.22.541336; journal version doi 10.1111/2041-210X.14272).

- Nighthawk's authors applied it to BirdVox recordings from Tompkins County, New York, in autumn 2015, the same area and season as Unit 01. On an annotated subset they report detection precision 0.51 and recall 0.89. These are their figures, not results of this project.
- **Possible overlap:** they mention "stations in the test dataset", which suggests other BirdVox stations were used in training. Whether Unit 01 was among them is not known, so agreement on Unit 01 could look better than on new data.
- It can answer at group or family level when the species is unclear.
- It does not run on Python 3.14 and would need its own environment. It was then installed and tried (below).

## Nighthawk trial

Installed in `.venv-nighthawk` (Python 3.10.22, Nighthawk 0.3.1, TensorFlow 2.12.1). `scripts/06a_nighthawk_trial.py` runs it on the same 30 candidates and 10 background clips as AST, with the authors' default settings. Files: `outputs/classification/nighthawk_*`.

### Same clips, both models

| | Result |
|---|---|
| Candidates with a Nighthawk decision | 19 of 30: 6 species, 8 group, 4 family, 1 order |
| Candidates left "uncertain" | 11 of 30 |
| Candidates holding an annotated call that got a decision | 17 of 23 |
| Background clips with a decision | 0 of 10 |
| Species decisions | Swainson's Thrush 3, White-throated Sparrow 2, Rose-breasted Grosbeak 1 |

- Nighthawk can only answer with American taxa, so its answers being plausible near Ithaca is expected and is not evidence that they are correct. AST's implausible answers are not possible here.
- No species or group decision can be checked, because BirdVox has no species labels.

### Known birds (`nighthawk_known_birds.csv`)

| Recording | Result |
|---|---|
| American Robin | Order only (Passeriformes); best species score is the robin, 0.33 |
| Swainson's Thrush | **Nothing detected** |
| Northern Cardinal | Nothing detected; the species is not one of Nighthawk's classes |

These recordings did not confirm species identification. They may not contain night flight calls, which is what Nighthawk was trained on; this was not checked by listening. So the Phase 6a condition (known recordings identified correctly) is **still not met** for either model.

### Speed

47 s for the 40 clips and 3 recordings (524 windows) on this PC, not counting model loading. The full 2,545 candidates have not been run.

### Recommendation and decision

Nighthawk was recommended for Phase 6b. **The project owner chose AST**, so all results below are from AST.

## All candidates (Phase 6b)

`scripts/06_classify.py` scored all 2,545 merged candidates (resumable; full scores in `outputs/classification/all_scores/`, not in git). `scripts/06b_regional.py` builds the regional view from the saved scores. Every candidate has one row in both views. All species outputs are **predicted and unverified**; no accuracy can be measured on BirdVox.

| | Raw view (9,736 classes) | Regional view (189 classes) |
|---|---|---|
| File | `raw_predictions.csv` | `regional_predictions.csv` |
| **Marked "uncertain" (top score below 0.1)** | **1,586 of 2,545 (62.3%)** | **2,373 of 2,545 (93.2%)** |
| Median top score | 0.069 | 0.012 |
| Top score at least 0.5 | 142 | 31 |

The 0.1 cut-off is a heuristic from the Phase 6a background clips (highest score 0.028), not a calibrated probability. Scores are per class, so restricting the classes does not raise the remaining scores; candidates whose top class was outside the list mostly become "uncertain".

- **Raw view:** the most common predictions are Eurasian species (for example `euroys1`, 123 candidates), which is implausible near Ithaca.
- **Regional view:** 172 candidates have a predicted species (54 thrush, 5 sparrow, 0 warbler, 113 other). The most common are Gray-cheeked Thrush (36), Great Crested Flycatcher (22), Blue Jay (19) and Swainson's Thrush (17). Being on the local list does not make a prediction correct.

### Regional list (`regional_species.csv`)

- Source: eBird bar chart for Tompkins County, New York (US-NY-109), 1900-2026, downloaded by the project owner and kept in `data/raw/` (not in git).
- Kept: species on at least 0.1% of September checklists (190; 189 are in the model). This threshold is a project choice.
- eBird codes come from the taxonomy file shipped with Nighthawk; older names are mapped in `configs/config.yaml`.

### Call-frequency check (`frequency_by_group.csv`)

Measured frequency of annotated calls inside each candidate (median if several). Candidates with no annotated call are left out.

| Group | Candidates | Median Hz | Middle half, Hz |
|---|---|---|---|
| Thrush | 52 | 3492 | 3000-3855 |
| Sparrow | 5 | 7078 | 7031-7172 |
| Warbler | 0 | not measured | not measured |
| Other | 94 | 3047 | 2777-5707 |
| Uncertain | 1781 | 3281 | 2859-6891 |

Thrush predictions sit lower than sparrow predictions, which agrees with the dataset authors' statement that thrushes differ from warblers and sparrows in centre frequency. **This is not species validation:** the model hears the frequency itself, there are only 5 sparrow predictions and no warbler predictions, and some thrush predictions are above 6,000 Hz.
