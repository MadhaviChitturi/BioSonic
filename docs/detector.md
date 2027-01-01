# CRNN detector: Unit 01 clip-level results

Trained by `scripts/03_train.py`, evaluated by `scripts/04_evaluate.py`. All files are in `outputs/detection/`; the settings used are in `config_used.yaml` and inside the checkpoint `models/crnn_birdvox_unit01.pth`.

## Model and training

- Four convolution blocks (batch norm, pooling), a bidirectional GRU over time, the strongest response over time, then two classes. 282,610 parameters (`training_check.json`).
- No original Colab architecture was available, so this is a new design.
- Class-weighted cross-entropy, 15 epochs, seed 42. The classes are balanced, so both weights are 1.
- Check before training: 32 clips were learned to 100% accuracy.
- Epoch 8 was chosen by lowest validation loss (`training_history.csv`).

## Results at threshold 0.5 (`metrics_val.json`, `metrics_test.json`)

| Split | Model | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|---|
| Validation | CRNN | 0.947 | 0.930 | 0.938 | 0.982 |
| Validation | Baseline, band mean and max | 0.881 | 0.689 | 0.773 | 0.899 |
| Validation | Baseline, band mean | 0.659 | 0.518 | 0.580 | 0.707 |
| Test | CRNN | 0.936 | 0.914 | 0.925 | 0.975 |
| Test | Baseline, band mean and max | 0.892 | 0.712 | 0.792 | 0.898 |
| Test | Baseline, band mean | 0.657 | 0.602 | 0.629 | 0.730 |

CRNN confusion counts:

| Split | Calls found | Calls missed | False positives | Background correct |
|---|---|---|---|---|
| Validation | 409 | 31 | 23 | 417 |
| Test | 393 | 37 | 27 | 403 |

Baselines are logistic regressions on each Mel band's mean, or mean and maximum, over the clip.

The test split was evaluated once, after the model was final. The script refuses to repeat it while `metrics_test.json` exists. Do not use test results or test error plots to tune anything.

## Limitations

- **Some overfitting.** At the chosen epoch the loss is 0.045 on train and 0.196 on validation. Later epochs fit train more closely without improving validation loss.
- **Unstable training.** After epoch 12 accuracy fell to 51% on both sets, although loss during that epoch was low, and it recovered in epoch 13. The cause was not investigated. The epoch 8 checkpoint was saved earlier and is not affected. A lower learning rate or a changed batch-norm momentum would be the first things to try if the model is retrained.
- **One training run.** Variation between seeds is not measured.
- **Validation is slightly favourable,** because it was used to choose the epoch.
- **Balanced, centred clips.** Half the clips are calls and every call is centred. A full night has far more background and off-centre calls. Phase 4 measures that.
- **The dawn peak is not tested.** See `docs/dataset.md`.
- **Labels are imperfect.** Many of the most confident errors show no obvious call in the spectrogram, and a few false positives contain a short broadband sound. Phase 5 checks errors by ear.
