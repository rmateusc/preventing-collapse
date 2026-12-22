# Baseline setup: findings (2026-11-26)

What was learned while setting up the JEPA baseline (`physics_jepa/`, from
helenqu/physical-representation-learning @ `bb77f7b`, paper arXiv:2603.13227) on the DGX Spark
(GB10) for The Well `active_matter`. The README is the reference for how to run things; `docs/performance.md` and `docs/probing.md` hold
the full tables; this file is the summary of what the evidence says, what it does not say, and what
to watch for in later experiments. Raw measurements are in `docs/perf/`.

## 1. Status

| Component | State | Evidence |
| --- | --- | --- |
| Environment (uv, torch 2.15.0+cu132, aarch64, no driver changes) | works | `uv.lock`; CPU test suite, 180 tests |
| Pretraining pipeline | works end to end | 4-epoch seeded run `phf3sgc2`: 6 h 10 min, exit status 0 |
| Checkpoints and resume | works | interrupted and resumed on the real pipeline, across speed tiers and under fp16 |
| Experiment tracking (wandb `preventing-collapse/experiment`) | works | losses, gradient norm, collapse diagnostics, throughput, temperatures, memory, code state |
| Thermal safety | works | peak CPU zone 64 °C in the 4-epoch run, 70.5 °C in the fast-tier runs, zero guard pauses |
| Speed tiers | work | 46 h / 31 h / 9 h projected for 30 epochs (reference / safe / fast) |
| Probing (evaluation) | works | one command per checkpoint; controls behave (permuted labels and mean predictor give R² ≈ 0) |
| **Reproduction of the paper's results** | **not done** | no 30-epoch run; the 4-epoch encoder does not beat a random encoder |

The infrastructure milestone is complete. The scientific replication is not: no run in this
repository has yet produced a representation that is measurably better than random initialisation,
and nothing here was compared with the numbers reported in the paper.

## 2. Pretraining behaves as the code specifies, and has not learned yet

4-epoch run `phf3sgc2` (seed 0, reference tier, batch 8 × 32 accumulation, 1618 steps per epoch):

- Validation loss fell 6.66 → 6.25 → 6.21 → 6.20: most of the decrease is in the first epoch.
- The prediction term (`repr_loss`) ended at 1.94. It is an MSE between embeddings of unit variance,
  so 2.0 is chance: **the predictor is barely better than guessing.**
- Token-level statistics look healthy throughout (std ≈ 1.0, effective rank ≈ 127 of 128).
- Sample-level statistics do not: the participation ratio of the spatially pooled validation
  embeddings fell 105 → 89 → 47 → 43. The variance and covariance terms act on tokens, so they
  can be satisfied by variation *within* a sample while samples become more alike.

Consequences for later experiments:

- **Watch `repr/val_pooled/*`, not only `repr/train/*`.** The token-level numbers stayed healthy
  while the sample-level ones degraded.
- 4 epochs is 13 % of the schedule (about 200 of 1517 optimizer updates). Whether the baseline
  learns anything is only answered by the full run.

## 3. Upstream behaviours worth knowing

Left unchanged so that the reference run is upstream's computation:

- **Warm-up is ignored.** `lr_scheduler_warmup_epochs: 2` is converted to steps only for iterable
  datasets; here it is 0 steps, in pretraining and in the probe head.
- **Input noise is as large as the signal.** `train.noise_std: 1.0` against per-channel standard
  deviations of 0.31–0.50 for ten channels and 0.002 for the concentration channel.
- **Validation uses noised inputs**, so `val/*` describes the noisy condition.
- The first optimizer step happens at batch 0 with a partial accumulation window.
- Pretraining has no seed (an opt-in `seed` key was added; `null` reproduces upstream).
- Encoder weights are saved when `(epoch + 1) % save_every == 0 and epoch > 0`.

Fixed, because the evaluation could not run otherwise (both in `physics_jepa/finetuner.py`, marked `[local]`):

- **Head size.** The linear head is built for 128 inputs and fed the flattened 25088-value feature
  map: a shape error for the fall26 config. New key `ft.pooling` (`mean` default, `flatten`).
- **Zero rows.** The training-embedding file was sized for 12950 windows while the loader delivers
  12928; 22 all-zero rows with all-zero labels were trained on.

## 4. The machine: the GPU is capped, speed comes from software

- Since the thermal shutdowns of 2026-11-11 the GPU runs at about 611 of 3003 MHz and 9–16 W under
  any load (about 5 TFLOPS fp32). No throttle reason is reported. The cap was left in place.
- Under the cap, training holds 61–71 °C with no guard pauses. Every heavy job still runs under
  `scripts/thermal_guard.sh` in tmux.
- Two thirds of the GPU time of the reference step is PyTorch's native kernel for the 7×7×7
  depthwise `Conv3d`. Data loading, loss, optimizer and tracking hooks are negligible.

| Tier | What changes | s / step | 30 epochs (projected) | Numerics |
| --- | --- | --- | --- | --- |
| `perf=reference` (default) | nothing | 3.33 | 46.2 h | bit-identical to upstream's loop |
| `perf=gb10_safe` | depthwise Conv3d evaluated as grouped cuDNN conv2d | 2.22 | 31.3 h | same arithmetic to fp32 round-off (gradient differs by 2.4e-6) |
| `perf=gb10_fast` | + channel groups of 4, fp16 autocast with GradScaler, `torch.compile` | 0.63 | 9.2 h | different arithmetic |

Not useful here: larger physical batches (the GPU is saturated at 8, and the batch size changes the
variance / covariance terms), `channels_last` (7× slower), cuDNN autotuning, autocast alone (5 %).

## 5. Mixed precision: safe when healthy, systematic error when collapsed

Gradients were compared with the safe tier at fixed weights on 8 real batches, in a healthy state
(4-epoch checkpoint) and in a deliberately collapsed one (300 steps without the variance and
covariance terms: token std 1.01 → 0.004, effective rank 122 → 6).

| State | bf16 gradient error | fp16 gradient error | Nature of the error |
| --- | --- | --- | --- |
| healthy | 8.9 % | 2.0 % | independent per batch, far below minibatch noise (batch-to-batch spread 270 %) |
| collapsed | 6–14 % | 0.35–0.85 % | **the same vector for every batch**: it does not average out |

- **bf16 is not usable for this project.** In the collapsed state it shifts the prediction loss by
  5 % in one direction and the pooled collapse diagnostics are wrong by a factor of two.
- **fp16 is the fast tier.** Its collapsed-state error is 16× smaller than bf16's.
- **The GradScaler cannot remove the fp16 error.** Raising its scale removes the gradient
  underflow (up to 100 % exactly-zero activation gradients at torch's default, because upstream
  divides the loss by 32 before `backward()`), but the gradient error is identical to three digits
  at every scale. By elimination it comes from half-precision rounding in the forward pass; this
  was not isolated directly.
- The scale has little headroom: `65536 × 32` gives non-finite gradients at initialisation. The
  default start is `65536 × accumulation steps / 4`, with torch's growth interval of 2000 updates.
- **Tier against seed.** Four half-epoch continuations of the 4-epoch checkpoint (safe and fp16,
  two seeds each): on every validation loss, collapse statistic and probe score the tier
  difference is 4–200× smaller than the seed difference (one tie, at 2–3e-4 in R²).

Rule for experiments: fp16 for runs in the healthy regime, provided every compared method uses the
same tier. For an experiment whose result is *whether or when* a model collapses or recovers, use
`gb10_safe`, or confirm one case under both tiers first.

## 6. Probing: what the evaluation can and cannot show

Frozen encoder → cached feature maps → ridge and kNN regression of (alpha, zeta) on standardised
features, penalty / k chosen on valid, reported on test with 95 % bootstrap intervals over the 26
test trajectories.

Test split, clean inputs, R²:

| Probe | alpha | zeta |
| --- | --- | --- |
| Raw input statistics, no encoder (ridge) | 0.978 | 0.831 |
| 4-epoch encoder, mean + std pooling (ridge) | 0.937 | 0.766 |
| Random encoder, mean + std pooling (mean of 3 seeds) | 0.942 | 0.793 |
| 4-epoch encoder, mean pooling (ridge, headline) | 0.853 | 0.495 |
| Random encoder, mean pooling (mean of 3 seeds) | 0.870 | 0.497 |
| Upstream SGD head, 4-epoch encoder | 0.637 | 0.315 |
| Upstream SGD head, random encoder | 0.766 | 0.169 |

1. **The 4-epoch encoder is not better than a random one.** Clean-input differences are inside
   their intervals. With the noise it was trained on (std 1.0) it is worse for alpha (0.31 against
   0.51). Expected, given section 2.
2. **The task is solvable without an encoder.** Per-channel mean and standard deviation of the raw
   clip predict both parameters better than any encoder feature, also on parameter combinations
   never seen in training (0.92 / 0.83). alpha and zeta set the amplitude of the field
   fluctuations. A high probe score is therefore not evidence of learned dynamics, and both
   encoders currently lose information the inputs carry.
3. **Mean pooling discards most of what is known about zeta.** Adding the standard deviation over
   positions lifts zeta from 0.50 to 0.77, for the random encoder too. Finer spatial grids do not help.
4. **Upstream's trained head is scale-confounded.** It stops far from the optimum of its own
   linear model and reports a "significant" zeta advantage for the trained encoder (+0.15) and an
   alpha disadvantage (−0.13); both vanish when the features are standardised or the fit is closed
   form. They reflect feature scale and offset, which is exactly what an anti-collapse term
   changes. It is logged for fidelity and must not be used to rank methods.
5. **Resolution.** With 26 test trajectories, and random encoders differing by seed, a difference
   between two methods should exceed about **0.07 in mean R² on the mean-pooling ridge probe
   (0.15 for zeta), or 0.03 on mean + std pooling (0.05 for zeta)** before it is read as an effect.

How to report a method: ridge on mean pooling with clean inputs as the headline, with its paired
bootstrap interval against the baseline (`scripts/compare_probes.py`), and beside it mean + std
pooling, the held-out-combination numbers, the random-encoder band and the raw-statistics floor.

## 7. Not verified

- No 30-epoch run exists, and no full epoch was run under either speed tier (projections come from
  150-step runs).
- The current fp16 scale default (`÷ 4`) was measured for gradients but not used in a training run.
- No collapse or recovery trajectory was trained under fp16.
- The spread of probe scores across pretraining seeds of one method is unknown (only the spread
  across random initialisations is measured).
- `flatten` pooling on real data; the upstream `physics_jepa.finetune` entry point after the fixes;
  the DISCO and MPP baselines.
- The four online probe runs predate the raw-statistics row (it is in `docs/perf/` and in the code).
- The fresh-clone replication was done at commit `3a314ff` and not repeated since.
- The course brief (`project.pdf`) is not in the repository; nothing was checked against it.

## 8. Recommended next steps

1. Run the 30-epoch baseline with `perf=gb10_fast` and a fixed seed (about 9 h), then probe it
   against the random band and the floor. This is the actual replication test.
2. If it still does not beat random, the first suspects are the input noise (std 1.0) and the
   ignored warm-up; change them as separate, labelled experiments, not in the reference run.
3. Before comparing anti-collapse criteria, run the baseline with a second seed to measure
   seed-to-seed spread of the probe.
