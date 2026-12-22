# Probing (evaluation of a frozen encoder)

_Moved here from the README on 2026-12-21, text unchanged apart from cross-references (the tracked probe, its reference numbers, upstream's finetuner). Overview and the commands to reproduce the results: [README](../README.md)._

_Note added 2026-12-21. This text was written on 2026-11-26, before the probe had its development
mode. Today the probe reports on a held-back half of the validation trajectories and does not
evaluate the test files unless `--final` is passed (module docstring of `preventing_collapse/probe.py`).
Where the text below says "reported on test", that is the `--final` behaviour. The reference numbers
of 2026-11-26 below were computed on the test split, in set-up checks of the probe itself (a 4-epoch
baseline encoder and randomly initialised encoders; wandb runs `i9ig8wth`, `lca4gq8g`, `dnkfscuc`,
`w3ue1wf0`, `ca67i03t`, `9emofsr3`). Six more probes, of 2026-12-10 to 12-12, also reported on the test
split; they are listed in the note above the table of `docs/final_experiments.md`._

Representation quality is judged by regressing the simulation parameters of `active_matter`
(alpha, zeta) from the frozen encoder's features. One command computes everything for one encoder:

```bash
scripts/launch_probe.sh --checkpoint checkpoints/<run>_<date>/ConvEncoder_<epoch>.pth 'wandb.tags=[probe]'
scripts/launch_probe.sh --checkpoint checkpoints/<run>_<date>/last.pt        # a resume checkpoint works too
scripts/launch_probe.sh --seed 43 --noise 0,1.0 'wandb.tags=[probe]'         # random encoder (null reference)
scripts/launch_probe.sh --checkpoint CKPT --shuffle-labels                   # control: permuted training labels
tmux attach -t jepa-probe                                                    # logs/probe_<date>.log, logs/guard_<date>.log
uv run --no-sync python scripts/compare_probes.py A/probe_results.json B/probe_results.json [--null]
```

`launch_probe.sh` is `launch_train.sh --entry preventing_collapse.probe`: the same start-up checks
in the foreground (dataset, paths, checkpoint fits the model, wandb login), thermal guard, tmux and
`.env` handling, one heavy job at a time. It writes `<head dir>/probe_results.json` (paths relative
to the repository), fills the wandb run summary (`headline/...`, `heldout/...`, `features/...`,
`upstream_head/...`) and logs the table below as `probe/results_table`. A full run takes 36
minutes for two input conditions and 20 for one, almost all of it the encoder pass (14 minutes per
condition for the 16650 windows); with cached embeddings 4 minutes.

## What is computed

The frozen encoder's (128, 14, 14) feature map of every 4-frame window (stride 1) of the train,
valid and test files is stored once per input-noise condition, together with the trajectory each
window comes from and its parameters. Everything else is computed from that cache:

- **Headline: closed-form ridge and kNN regression** on features standardised with the training
  statistics (fit on train; penalty / k chosen per target on valid; reported on test). R2 per
  target and their mean, each with a **95 % interval from a bootstrap over the 26 test
  trajectories** (the 74 windows of a trajectory overlap and share one label, so windows are not
  independent samples and resampling windows would understate the uncertainty).
- **Poolings**: `mean` (128 features; the headline), `meanstd` (mean and standard deviation over
  positions, 256), `grid2` (2 x 2 regional means, 512), `grid7` (7 x 7, 6272); `--poolings mean,flatten`
  would add the whole map (25088, dual-form ridge; implemented and unit-tested, not run on real data).
- **Held-out parameter combinations**: all trajectories of all three splits are regrouped with a
  fixed seed (`--heldout-seed`, default 0) so that 9 of the 45 (alpha, zeta) combinations are never
  seen by the fit (`heldout_combination_split`: whole combinations to test, 15 % of the remaining
  trajectories to model selection, no trajectory in two folds). In the official splits every
  valid / test combination also occurs in training, so the standard number measures recognition
  of seen parameter values on new trajectories; this one measures interpolation between them.
- **Input-noise conditions** (`--noise`): by default clean inputs (`ft.noise_std`, upstream's
  choice) and, for a checkpoint, the noise level it was pretrained with (`train.noise_std` of its
  run): clean inputs are a distribution shift for an encoder trained on noisy ones.
- **Collapse diagnostics of the probe features** (`features/<condition>/<split>/...`): effective
  rank, participation ratio, RankMe (`rankme`, `rankme_centered`), per-dimension std (mean, min) and the
  median `|mean| / std`, from
  `preventing_collapse/repr_metrics.py`, so the probe score and the state of the representation
  sit in one run.
- **No-encoder floor** (`raw_statistics`): the same ridge / kNN on the per-channel mean and standard
  deviation of the *raw input clips* (plus their log magnitude and squares, 66 features). Computed
  once per dataset and noise condition and cached in `<cache_path>/raw_statistics/`;
  `--raw-baseline-only` computes just this.
- **SGD head on raw and on standardised features**: upstream's head optimisation (below)
  re-implemented on tensors (`probe_eval.sgd_linear_head`).
- **Upstream trained head** (first condition): `JepaFinetuner`'s own head, trained by upstream's
  loop, with per-epoch `probe/upstream_head/{train,val}/...` curves. Kept for fidelity with the
  upstream protocol and labelled as such: **it is scale-confounded** (see the reference numbers)
  and must not be used to rank methods.

Embedding caches live in `<cache_path>/embeddings/<run dir>__<file>__<condition>__<key>/`. `key`
hashes the encoder weights actually loaded, the dataset files (names and sizes), the input noise
and the dataset / model settings (`key.json`); a directory without its `COMPLETE` marker is
discarded. Not covered by the key: the code that computes the embeddings beyond `CACHE_FORMAT`,
and dataset content changed in place without a change of file size. The wandb run
(`job_type="probe"`, group of the pretraining run) records the checkpoint path and hash, the
pretraining run's wandb id and git commit, and whether the checkpoint equals the encoder in `last.pt`.

## Reference numbers and what this probe can resolve (2026-11-26)

**Headline metric: ridge on mean-pooled features, clean inputs, test split, reported as R2 with its
trajectory-bootstrap interval, and for a comparison of two encoders as the paired
trajectory-bootstrap interval of the difference.** Beside it, always: ridge on mean+std pooling, the
held-out-combination numbers, the random-encoder band and the raw-statistics floor. The paired
interval covers the sampling of test trajectories only; it says nothing about how much an encoder
would change with another pretraining seed.

Encoders: the 4-epoch baseline checkpoint (`...baseline-4ep-setup-check_2026-11-26_00-47-11/ConvEncoder_3.pth`,
pretraining run phf3sgc2, trained with input noise 1.0) and three randomly initialised encoders
(seeds 42, 43, 44) as a null band. 12950 / 1776 / 1924 windows from 175 / 24 / 26 trajectories.
R2 on the test split with the 95 % trajectory-bootstrap interval; "random" is the mean over the
three seeds with their range; "difference" is trained minus the mean random encoder with its
paired-bootstrap interval. Code: commit 3a314ff plus the working tree recorded in each run's
`code_state.patch`; raw results in `docs/perf/probe_*.json`, table by `scripts/compare_probes.py`.

**Clean inputs (upstream's condition)**

| probe (pooling) | | alpha R2 | zeta R2 | mean R2 |
| --- | --- | --- | --- | --- |
| **ridge (mean)**, headline | trained | 0.853 [0.76, 0.89] | 0.495 [0.31, 0.57] | 0.674 [0.57, 0.70] |
| | random | 0.870 (0.844..0.890) | 0.497 (0.453..0.550) | 0.683 (0.665..0.697) |
| | difference | -0.017 [-0.07, +0.02] | -0.001 [-0.08, +0.08] | -0.009 [-0.05, +0.03] |
| **kNN (mean)**, headline | trained | 0.867 [0.76, 0.92] | 0.324 [0.07, 0.44] | 0.596 [0.46, 0.65] |
| | random | 0.891 (0.878..0.903) | 0.396 (0.374..0.411) | 0.643 (0.639..0.647) |
| | difference | -0.024 [-0.06, -0.00] | -0.072 [-0.15, +0.00] | -0.048 [-0.09, -0.01] |
| ridge (meanstd) | trained | 0.937 [0.87, 0.97] | 0.766 [0.65, 0.82] | 0.852 [0.79, 0.88] |
| | random | 0.942 (0.941..0.942) | 0.793 (0.777..0.805) | 0.867 (0.859..0.874) |
| | difference | -0.005 [-0.01, -0.00] | -0.026 [-0.06, +0.00] | -0.016 [-0.03, -0.00] |
| kNN (meanstd) | trained | 0.930 [0.86, 0.97] | 0.693 [0.51, 0.77] | 0.812 [0.71, 0.85] |
| | random | 0.945 (0.933..0.955) | 0.625 (0.587..0.685) | 0.785 (0.767..0.820) |
| ridge (grid2) | trained / random | 0.868 / 0.880 | 0.536 / 0.522 | 0.702 / 0.701 |
| ridge (grid7) | trained / random | 0.805 / 0.833 | 0.422 / 0.443 | 0.613 / 0.638 |
| SGD head, standardised features (mean) | trained | 0.813 [0.72, 0.85] | 0.453 [0.25, 0.55] | 0.633 [0.52, 0.67] |
| | random | 0.857 (0.827..0.875) | 0.452 (0.382..0.523) | 0.654 (0.625..0.675) |
| upstream trained head = SGD head on raw features (mean), **scale-confounded** | trained | 0.637 [0.47, 0.71] | 0.315 [0.11, 0.41] | 0.476 [0.34, 0.53] |
| | random | 0.766 (0.752..0.775) | 0.169 (0.123..0.209) | 0.468 (0.447..0.492) |
| | difference | -0.129 [-0.24, -0.06] | +0.146 [+0.02, +0.31] | +0.008 [-0.04, +0.06] |
| held-out combinations: ridge (mean) | trained / random | 0.542 / 0.488 (0.415..0.537) | 0.203 / 0.245 (0.105..0.327) | 0.373 [0.08, 0.50] / 0.366 (0.321..0.419) |
| held-out combinations: kNN (mean) | trained / random | 0.689 / 0.687 | 0.113 / 0.133 | 0.401 [0.16, 0.50] / 0.410 (0.369..0.450) |
| held-out combinations: ridge (meanstd) | trained / random | 0.826 / 0.831 | 0.769 / 0.778 | 0.798 [0.70, 0.84] / 0.804 (0.787..0.823) |
| **no encoder: ridge on raw input statistics** (floor) | - | 0.978 [0.96, 0.99] | 0.831 [0.74, 0.87] | 0.905 [0.86, 0.92] |
| no encoder: kNN on raw input statistics | - | 0.935 [0.87, 0.97] | 0.831 [0.73, 0.87] | 0.883 [0.84, 0.90] |
| no encoder, held-out combinations: ridge / kNN | - | 0.915 / 0.805 | 0.833 / 0.760 | 0.874 [0.82, 0.90] / 0.782 [0.70, 0.82] |
| predict the training-label mean | either | -0.002 | -0.004 | mse_norm 0.894 |
| control: ridge / kNN (mean), permuted training labels | trained | 0.006 / 0.008 | 0.001 / -0.023 | 0.003 / -0.008 |

**Input noise 1.0 (the trained encoder's pretraining condition; random: seed 42 only)**

| probe (pooling) | | alpha R2 | zeta R2 | mean R2 |
| --- | --- | --- | --- | --- |
| ridge (mean) | trained | 0.314 [0.07, 0.41] | 0.014 [-0.21, 0.03] | 0.164 [-0.01, 0.20] |
| | random 42 | 0.506 | -0.005 | 0.251 |
| | difference | -0.192 [-0.30, -0.12] | +0.019 [-0.01, +0.05] | -0.087 [-0.15, -0.04] |
| kNN (mean) | trained / random 42 | 0.069 / 0.308 | 0.011 / 0.015 | 0.040 / 0.162 |
| ridge (meanstd) | trained | 0.569 [0.35, 0.65] | 0.178 [-0.08, 0.24] | 0.374 [0.19, 0.42] |
| | random 42 | 0.702 | 0.140 | 0.421 |
| | difference | -0.133 [-0.22, -0.09] | +0.038 [-0.07, +0.14] | -0.048 [-0.11, -0.00] |
| held-out combinations: ridge (mean) / (meanstd) | trained | -0.635 / 0.134 | -0.474 / -0.013 | -0.555 / 0.060 |
| | random 42 | -0.115 / 0.232 | -0.426 / 0.040 | -0.270 / 0.136 |
| **no encoder: ridge on raw input statistics** (floor) | - | 0.930 [0.84, 0.99] | 0.748 [0.60, 0.81] | 0.839 [0.76, 0.88] |
| no encoder: kNN on raw input statistics | - | 0.896 [0.79, 0.95] | 0.443 [0.13, 0.57] | 0.670 [0.50, 0.73] |
| no encoder, held-out combinations: ridge | - | 0.780 | 0.733 | 0.756 [0.64, 0.81] |

(The no-encoder rows come from `--raw-baseline-only`, run after the probe runs listed below; those
runs' own files and wandb tables predate the row. `docs/perf/probe_raw-statistics-baseline_2026-11-26.json`.)

Probe features (mean pooling, train split): clean, trained: effective rank 3.8 of 128,
participation ratio 2.3, std mean 0.14, median |mean|/std 1.9; clean, random: effective rank
2.5 / 3.2 / 4.0, median |mean|/std 4.9 / 3.5 / 4.9. With noise 1.0: effective rank 94.7 (trained)
and 94.2 (random 42).

Online runs (tags `probe`, `setup-check`; https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/<id>):
trained `dnkfscuc`, random 42 `w3ue1wf0`, random 43 `ca67i03t`, random 44 `9emofsr3`. (The runs
`i9ig8wth` and `lca4gq8g` are the first version of the probe, upstream head and an unstandardised
least-squares fit only.)

What these numbers say:

- **The 4-epoch encoder is not better than a random one** on any headline metric: clean
  differences are inside or at the edge of their intervals and slightly negative; with the input
  noise it was trained on, it is clearly *worse* than the random encoder for alpha (-0.19).
  The pretraining run's prediction loss was still at chance level, so this is the expected null
  result; it also means no positive result has been produced with this probe yet.
- **The parameters can be read off the raw inputs without any encoder.** A ridge fit on the
  per-channel mean and standard deviation of the input clip gives 0.98 / 0.83 (alpha / zeta), above
  every encoder probe here, including mean+std pooling (0.94 / 0.77 trained, 0.94 / 0.79 random),
  and it keeps that on unseen parameter combinations (0.92 / 0.83). alpha and zeta set the
  amplitude of the field fluctuations, and amplitudes are enough. Consequences: (i) the mean+std
  probe largely reads fluctuation amplitude that any convolutional stack passes through, so on that
  probe a method shows learning only **above the random-encoder band** (0.859-0.874 mean R2), and
  even the band is below the floor; (ii) a high probe score is not by itself evidence of a learned
  representation on this dataset; (iii) the encoders, trained or random, currently *lose*
  information the input statistics carry.
- **Mean pooling throws away most of what is known about zeta.** Adding the per-channel standard
  deviation over positions raises zeta from 0.50 to 0.77 (0.94 for alpha), for the random encoder
  as well, and holds up on unseen parameter combinations (0.77), where mean pooling drops to 0.20.
  Finer spatial grids do not help (grid2 +0.03, grid7 worse; 2 x 2 or 7 x 7 kNN is poor). The
  information is in the spread of the activations, not in their layout, and since a random
  encoder has it too, it is a property of the input statistics the architecture passes through.
- **The upstream trained head is scale-confounded.** Its optimisation is reproduced exactly by
  `sgd_linear_head` on raw features (0.637 / 0.315 both ways); it stops far from the optimum of
  the same linear model (0.853 / 0.495), and standardising the features closes most of that gap
  (0.813 / 0.453). On the raw features it reports a "significant" zeta advantage of the trained
  encoder (+0.146 [+0.02, +0.31]) and an alpha disadvantage (-0.129) that both disappear with
  standardisation or a closed-form fit: they reflect the scale and offset of the features (median
  |mean|/std 1.9 against 3.5-4.9), which is exactly what an anti-collapse term changes.
- **Noise.** Probing with input noise 1.0 lowers everything (alpha 0.85 -> 0.31, zeta to zero under
  mean pooling) for both encoders. The noise is as large as or larger than the signal: the
  per-channel standard deviation of a clean input clip is 0.002 for the concentration channel and
  0.31-0.50 for the other ten, and 1.00 / 1.05-1.15 once noise of std 1.0 is added. That the
  encoders' features carry little under noise is therefore likely a property of the noise level;
  the raw statistics still give 0.93 / 0.75, because a per-channel variance averages the noise out
  over 200 000 values. The clean condition remains the headline; the noisy one shows whether an
  encoder has become robust to the noise it was trained with (this one has not).
- **Controls.** With permuted training labels every probe is at zero; the mean predictor is at zero.

**Resolution.** Two things limit what difference between two methods this probe can call real.
(1) The test set has 26 trajectories: the paired trajectory bootstrap of a difference between two
encoders has a 95 % half-width of about 0.04-0.07 in mean R2 for the mean-pooling ridge probe
(0.04 for alpha, 0.08-0.14 for zeta) and about 0.015 for the meanstd ridge probe (0.01 alpha,
0.03 zeta). (2) Encoders that differ only in their random seed differ by up to 0.03 in mean R2
(0.05 alpha, 0.10 zeta) with mean pooling and 0.014 (0.001 alpha, 0.03 zeta) with meanstd; this
is the spread among untrained encoders, the spread among trained runs of one method is not
measured yet. A difference between two methods should therefore exceed roughly **0.07 in mean R2
(0.15 in zeta) on the mean-pooling ridge probe, or 0.03 (0.05 in zeta) on the meanstd probe**,
before it is read as an effect, and should be confirmed by the paired interval from
`compare_probes.py` and, for anything near those sizes, by a second pretraining seed. The kNN
probe is less precise for zeta (interval half-width about 0.2 on its own) and is best used as a
check that a ridge difference is not an artefact of linearity. The held-out-combination numbers
have wider intervals still (45 trajectories, but 9 label values).

## What upstream's finetuner does (the "upstream trained head" row)

- **Encoder.** `--trained_model_path` is a file holding the encoder `state_dict` (the
  `ConvEncoder_<epoch>.pth` files; not `last.pt`). It is loaded strictly into a `ConvEncoder` built
  from `model.*` (a `module.` prefix is stripped). Without a path the encoder keeps its random
  initialisation. The encoder is **frozen**: `eval()`, `requires_grad=False`, `torch.no_grad()`.
  Nothing called "finetuning" updates it, also not with `ft.not_from_embeddings=true` (which only
  recomputes the embeddings in every step instead of storing them).
- **Embeddings.** The `context` clip (4 frames, 11 channels, 224 x 224; windows with stride
  `dataset.offset` = 1; `ft.noise_std` = 0, i.e. clean inputs although pretraining used noise 1.0)
  of every example of the **train** and **valid** splits is encoded once, in batches of
  `ft.batch_size`, and written as float32 HDF5 to `ft.embeddings_dir`; the files are then read back
  into memory. Upstream stores the raw feature map `(128, 14, 14)`: there is no pooling in the
  non-attentive path. The training loader shuffles and drops the last partial batch (12928 of the
  12950 windows are embedded); valid has 1776 windows, test 1924.
- **Labels.** `physical_params` are the HDF5 `scalars` in sorted key order without `L`, i.e.
  `[alpha, zeta]` (checked against the files: alpha in {-1..-5}, zeta in {1,3,..,17}; `stats.yaml`
  of the dataset only has field statistics). They are standardised with constants hard-coded in
  `BaseFinetuner`: means `[-3, 9]`, stds `[1.41, 5.16]`, the population statistics of that grid.
- **Head and loss.** `ft.task=regression`: `nn.MSELoss` over both standardised targets
  (`classification` / `binary_classification` use cross-entropy / BCE with accuracy and macro-F1).
  `ft.use_attentive_pooling=true` selects an `AttentiveClassifier` (one cross-attention query over
  the 196 tokens, then a linear layer); otherwise `ft.head_type` is `linear` (`RegressionHead`, one
  `nn.Linear`) or `mlp` (`RegressionMLP`, one hidden layer of 32).
- **Optimisation.** `Trainer.training_loop` on the stored embeddings: AdamW (`ft.lr` = 1e-3 in the
  fall26 config, which overrides the 1e-5 of `configs/ft/linear.yaml`; weight decay 0.01), cosine
  schedule to `min_lr` 0, `ft.num_epochs` = 100, batch 32 with gradient accumulation over 8 batches
  (`target_global_batch_size` defaults to 256), seed 42 (`finetune.py --seed`).
  `lr_scheduler_warmup_epochs: 2` has **no effect**: `train.py` multiplies it by the epoch length
  only for iterable datasets, so the warm-up is 0 steps. The same holds for pretraining.
- **Reported.** `train/loss` every `report_every` batches and `val/loss` after every epoch, both the
  MSE in standardised units averaged over the two targets. Nothing per target, no R2, no test split,
  no model selection: the result is the head after the last epoch.

## Deviations from upstream (decisions to confirm)

1. **Head input (bug fix, needed to run at all).** Upstream builds the linear / MLP head with
   `in_dim = embed_dim` (128) and feeds it the flattened map (128 * 14 * 14 = 25088 values): a shape
   error for every CNN config without attentive pooling, including the fall26 one. New key
   `ft.pooling`: `mean` (default) averages the map over its 14 x 14 positions, so the head has the 128
   inputs upstream constructs it with; `flatten` keeps the map and sizes the head to 25088 inputs.
2. **Zero rows (bug fix, upstream entry point).** Upstream sized the training-embedding file for
   all 12950 windows while its loader delivers 12928; the remaining 22 rows stayed all-zero
   embeddings with all-zero labels and were trained on. `physics_jepa.finetune` now writes exactly
   the rows it has. The probe entry point does not use that code path: it embeds every window in
   dataset order (12950 / 1776 / 1924), because the bootstrap and the held-out split need to know
   which trajectory a row belongs to.
3. **Everything under "What is computed" except the last item** is ours, not upstream's.
4. **Seeding.** The random-initialisation encoder is built right after seeding and the generators
   are re-seeded once the embeddings are available, so a run does not depend on a cache hit.
