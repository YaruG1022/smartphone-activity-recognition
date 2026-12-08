# SimCLR for six-class smartphone activity recognition

## Results

Mean macro-F1 over seeds 570, 571 and 572. The last column is the paired test difference in percentage points.

| Labeled windows | Validation scratch | Validation masked | Validation SimCLR | Test scratch | Test masked | Test SimCLR | SimCLR minus scratch (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 0.9271 | 0.9328 | 0.9257 | 0.9021 | 0.8985 | 0.8987 | -0.35 |
| 25% | 0.9305 | 0.9373 | 0.9298 | 0.9093 | 0.9021 | 0.8966 | -1.27 |
| 100% | 0.9358 | 0.9420 | 0.9418 | 0.9108 | 0.9085 | 0.9225 | +1.17 |

With all 5,658 labeled windows, the SimCLR CNN reached a mean test macro-F1 of 0.9225. Its gains over scratch were +0.20, +0.91 and +2.40 percentage points for seeds 570, 571 and 572. With 10% labels it exceeded scratch in two of three runs, but the drop in the third run brought the average below scratch. At 25% labels it scored below scratch in all three runs. These results support a full-label gain on this subject split. The two smaller budgets give no evidence of an average label-efficiency gain over scratch in this configuration.

## Method

Each of the 5,658 training windows supplies its own positive pair. Generate two independent views of its 128 samples by multiplying each sensor triad by a gain drawn uniformly from 0.9 to 1.1, then adding independent Gaussian noise with standard deviation 0.05 in standardized channel units. Both views retain the original time order and sensor axes. Other windows in the same minibatch supply negatives, even when two participants perform the same activity.

Pass both views through the shared 1D CNN and concatenate temporal mean and max pooling. A two-layer projection head (128 → 128 → 64, with ReLU between the layers) embeds each view for the symmetric NT-Xent loss. The loss uses cosine similarity with temperature 0.2. Pretrain for 15 epochs with batches of up to 128 windows and AdamW. Discard the projection head and fine-tune the encoder and a six-class head end to end. This adapts [SimCLR (Chen et al., 2020)](https://proceedings.mlr.press/v119/chen20j.html) to inertial signals.

The scratch and masked-reconstruction scores come from the [existing desktop experiment](../desktop-v1/README.md). All three methods use the same 16 training, five validation and nine test subjects, the same seeds (570, 571, 572), and the same labeled windows per seed (566, 1,415 and 5,658). Fine-tuning uses the same classifier initialization for the head, minibatch order, AdamW settings, early stopping and best-validation-macro-F1 checkpoint rule. The official test set was previously scored for the desktop experiment. This follow-up freezes every SimCLR checkpoint before scoring that set. Seed variation reflects a single subject split. Phone recordings were outside this experiment.

## Reproduce

From the repository root, use the environment and prepared UCI HAR data described in the [ML guide](../../../ml/README.md).

```shell
python -m pip install -e "./ml[supervised]"
python ml/scripts/run_simclr.py fit
python ml/scripts/run_simclr.py evaluate
```

The default output is `ml/outputs/simclr-v1`. To use another prepared-data or output directory, pass the same `--data` or `--output` to both commands. The fit stage requires a new output directory. The [training record](freeze.json) contains checkpoint and label-subset hashes, selected epochs and pretraining losses. The [evaluation record](test-results.json) contains run-level scores, six-class confusion matrices and the three-method comparison.
