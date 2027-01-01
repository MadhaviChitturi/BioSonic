# Clip dataset: Unit 01

Built by `scripts/02_build_clips.py`. All settings are in `configs/config.yaml`; the copy used is `outputs/dataset/config_used.yaml`.

## Counts (`outputs/dataset/clip_counts.csv`)

| Split | 10-minute blocks | Share of calls | Call clips | Background clips |
|---|---|---|---|---|
| Train | 41 | 70.1% | 2,048 | 2,048 |
| Validation | 14 | 15.2% | 440 | 440 |
| Test | 11 | 14.7% | 430 | 430 |

Of 2,926 annotated calls, none fell outside the recording and 8 were dropped within 2 s of a boundary between splits.

## Definitions

- **Call clip (label 1):** 1 s centred on an annotated time. It is a training example, not an exact call boundary. 687 call clips overlap another call clip, because calls are often under 1 s apart. Overlapping clips are always in the same split.
- **Background clip (label 0):** 1 s centred at least 2 s from every annotated call, never overlapping another background clip. It can still contain unannotated birds or other animals.

## Features

`clip_to_pcen` in `src/biosonic/features.py` is the only feature function. No original Colab settings were available, so it uses librosa's documented PCEN defaults (gain 0.98, bias 2, power 0.5, time constant 0.4 s, eps 1e-6) with the recommended 2**31 scaling of float audio, on a magnitude Mel spectrogram.

The PCEN smoother starts from each band's mean level within the clip. This removes the bright start-up band and uses nothing outside the clip, so training and sliding-window features are identical.

A checkpoint from the earlier Colab work will not match these features unless its settings were the same.

## Split

Whole 10-minute blocks are assigned, balancing the share of calls and the mix of busy and quiet blocks in each quarter of the night (`outputs/split_blocks.csv`).

No validation or test block may hold more than half of that split's target calls. This keeps blocks 63 and 64 in train. They hold 845 calls in 20 minutes, and either one would have dominated a score.

## Limitations

- **The dawn peak is not tested.** The two busiest blocks are only in train, so results for the densest calling cannot be measured independently on Unit 01.
- **Too little background in the peak.** Blocks 63 and 64 needed 845 background clips but had room for 216. The 2 s rule was kept, and the missing 629 were spread over other training blocks.
- **Time of night is partly linked to the label in train.** Hour 0 is mostly background and hour 10 mostly calls. In validation and test, every block has equal numbers of both, so guessing from the time of night cannot raise those scores.
- **Same night, same recorder.** Blocks are separated in time but are not an independent night or location.
- **Balanced clips are easier than a real night,** where background is far more common. Phase 4 measures that.
