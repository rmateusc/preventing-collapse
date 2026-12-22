# Speed (`perf:` settings)

_Moved here from the README on 2026-12-21, text unchanged apart from cross-references (speed tiers, mixed precision, benchmarks). Overview and the commands to reproduce the results: [README](../README.md)._

The reference config trains at 3.32 s per step of 8 samples on the DGX Spark (GB10), about 46 hours
for 30 epochs. Profiling (`scripts/bench_step.py profile`) puts two thirds of the GPU time in PyTorch's
own `conv_depthwise3d` CUDA kernels, the 7x7x7 depthwise `Conv3d` of the nine 3D residual blocks
(58 % in their backward pass, 10 % forward). Data loading (0.4 %), the loss (9 ms), the optimizer step (3 ms)
and the tracking hooks (not measurable per step, 0.35 s per report) do not matter.

Speed options live in the `perf:` section of the config. They are **off by default**
(`configs/perf/reference.yaml`): the default config trains bit-identically to upstream's loop, and
`tests/test_perf.py` checks that. Two tiers are provided, selected by one override:

```bash
scripts/launch_train.sh perf=gb10_safe [other overrides]     # class b: fp32, round-off equivalent
scripts/launch_train.sh perf=gb10_fast [other overrides]     # class c: + fp16 autocast (GradScaler) + torch.compile
scripts/launch_train.sh perf.cudnn_benchmark=true            # any single flag
```

The `perf` section and the derived `perf_numerics_class` are part of the run config in wandb.
Checkpoints (`ConvEncoder_*.pth`, `last.pt`) are interchangeable between all settings, and a run
can be resumed under another tier. A seeded run sees the same data order and input noise under
every tier. The section is applied by `preventing_collapse.train` (what the launcher runs);
upstream's `physics_jepa.train_jepa` entry point and the probe ignore it (probe embeddings are
always computed on the reference path).

| flag | what it does | numerics |
| --- | --- | --- |
| `depthwise3d: conv2d` | evaluates the 7x7x7 depthwise `Conv3d` as a grouped cuDNN `conv2d` over (channel, frame) pairs (`DepthwiseConv3dAs2d`); same parameters, same `state_dict` | **b** with `depthwise3d_group_width: 1` |
| `depthwise3d_group_width: n` | merges n channels per cuDNN group, zero-filled cross weights; lets cuDNN use the tensor cores | **c** in fp32 (the conv then runs in TF32); under `amp` it is covered by the autocast change |
| `amp: fp16` / `bf16` | autocast for encoder and predictor; the loss is computed in fp32. fp16 uses a `GradScaler` (state in `last.pt`; `amp_init_scale`, `amp_growth_interval`), installed by the trainer mixin without editing upstream's loop | **c**; bf16 is not for collapse experiments, see "Mixed precision" |
| `compile: true` | `torch.compile` of the encoder / predictor forward (works on aarch64; 50-110 s compile time at start-up, again for the first validation pass) | **c** (measured, see below) |
| `cudnn_benchmark`, `channels_last` | cuDNN autotuning; channels-last memory format | b; no gain here |
| `cudnn_tf32`, `matmul_precision` | TF32 switches of torch | c |

Numerics classes: **a** bit-identical to the reference path; **b** the same arithmetic up to fp32
round-off; **c** a different arithmetic.

**Which tier for what.** `gb10_safe` is the default for experiments: it is the reference computation.
`gb10_fast` (fp16) is 3.5x faster than safe; its evidence and limits are in "Mixed precision" below.
Read that section before using it for a run whose point is the behaviour near collapse.

## First 150 batches from initialisation (real pipeline)

Seeded runs through `scripts/launch_train.sh` on real data (seed 0, 150 batches of 8, then a full
validation pass of 222 batches; `WANDB_MODE=offline`, 2026-11-26), compared with
`scripts/compare_runs.py` at identical steps (`docs/perf/pipeline_compare_2026-11-26.txt`).
Deviations are the largest relative difference to the reference run over all report rows (steps 0,
25, ..., 125) and the validation row.

**What this check covers, and what it does not.** It measures speed, and it shows that the tiers run
the same experiment (same batches, same first-batch loss). As evidence for the *numerics* of the
class-c tiers it is weak: the run starts from initialisation, where the residual branches are scaled
by 1e-6 and contribute almost nothing, and it makes only 5 optimizer updates, so agreement with the
reference is close to automatic. The evidence that matters for mixed precision is in the next
section.

| | reference | `gb10_safe` | `gb10_fast` (fp16) | `gb10_fast perf.amp=bf16` | bf16, `perf.compile=false` |
| --- | --- | --- | --- | --- | --- |
| numerics class | a | b | c | c | c |
| s / step (8 samples) | 3.327 | 2.218 | 0.627 | 0.624 | 1.121 |
| samples / s | 2.41 | 3.61 | 12.76 | 12.82 | 7.14 |
| speed-up | 1.00 | 1.50 | 5.31 | 5.33 | 2.97 |
| validation pass (with `compile`: includes compiling the eval graph once) | 164 s | 169 s | 91 s | 68 s | 98 s |
| peak CUDA memory | 12.3 GB | 12.3 GB | 6.0 GB | 6.0 GB | 7.4 GB |
| GPU clock / power (median) | 611 MHz / 11.7 W | 611 MHz / 11.5 W | 611 MHz / 8.8 W | 611 MHz / 9.4 W | 611 MHz / 10.9 W |
| peak CPU zone, guard freezes | 60.8 C, 0 | 62.7 C, 0 | 61.7 C, 0 | 63.7 C, 0 | 64.7 C, 0 |
| `train/loss` deviation | - | 3.4e-7 | 6.2e-6 | 5.0e-5 | 4.3e-5 |
| `train/{repr,std,cov}_loss` | - | 4.3e-7, 2.5e-7, 5.0e-6 | 3.8e-5, 2.4e-5, 2.4e-4 | 3.8e-4, 2.0e-4, 2.6e-3 | 4.0e-4, 1.9e-4, 3.3e-3 |
| `train/grad_norm` | - | 7.9e-6 | 7.2e-4 | 3.5e-3 | 2.7e-3 |
| `repr/train/{ctx,pred}/erank` | - | 1.3e-6, 8.2e-6 | 7.7e-5, 2.3e-4 | 4.1e-4, 1.4e-3 | 3.5e-4, 2.3e-3 |
| `val/loss`, `val/cov_loss` | - | 1.7e-7, 9.1e-7 | 3.5e-7, 3.0e-5 | 5.6e-5, 2.1e-3 | 2.0e-5, 2.3e-3 |
| `repr/val_pooled/{ctx,pred}/erank` | - | 1.1e-6, 4.7e-6 | 1.0e-4, 1.8e-4 | 7.0e-4, 4.7e-3 | 6.3e-4, 5.3e-3 |
| per epoch (1618 steps + validation) | 1.54 h | 1.04 h | 0.31 h | 0.30 h | 0.53 h |
| **30 epochs (projected)** | **46.2 h** | **31.3 h** | **9.2 h** | 9.0 h | 15.9 h |

The projections are `1618 * s/step + validation`, from these 150-step runs; no full epoch was run
under a tier. With `compile` add roughly 2 minutes once per run for compilation (the first step
took 50-110 s in the benchmark, depending on batch size). All runs started from the same weights and
saw the same batches (first-batch loss equal to all printed digits between reference and safe).
(The two bf16 runs predate the fix that upcasts hooked activations before pooling, so their
`repr/val_pooled` values were averaged in bf16.)

Cross-tier checkpoints were exercised on the real pipeline too: a `gb10_safe` run stopped after
10 batches was resumed with `--resume perf=gb10_fast` (then bf16), stopped again after 10 more, and
finished under the reference settings (`logs/train_2026-11-26_11-0{6,7,8}-*.log`). A resume under
another tier is recorded in the run config (`resume.perf_changed`, `perf_at_save`, `perf_now`), and
`last.pt` carries the GradScaler state and the scale of its pending gradients, so fp16 runs can be
resumed as fp16 or as any other tier (unit-tested, and one fp16 run resumed on the real pipeline, see
the next section).

## Mixed precision: where it is safe

`scripts/grad_bias_check.py` compares, at fixed weights, the full gradient of 8 real batches under
a mixed-precision tier with the gradient under `gb10_safe` (same batches, same row shuffle in the
loss; rows in `docs/perf/grad_bias_check_2026-11-26.jsonl`). Both fast variants use conv2d with
group width 4 and no `compile`. Three states:

- **healthy**: the 4-epoch baseline checkpoint (token std 1.0, effective rank 127 of 128);
- **collapsed**: that checkpoint trained 300 further steps with `std_coeff=0 cov_coeff=0` (one
  update per step, lr 1e-3; `gb10_safe`). Collapse confirmed before measuring: token std 1.01 ->
  0.004, token effective rank 122 -> 6, prediction loss 1.95 -> 1e-4, `std_loss` 0.008 -> 0.989;
- **collapsed, full loss**: the same weights with the normal coefficients (2 / 40 / 2), i.e. the
  gradient that has to pull the model out of collapse.

| state | dtype | gradient rel. deviation (mean / max over batches) | cosine to safe gradient (min) | bias statistic (1 = noise, 2.83 = one systematic vector) | error cosine between batches | loss terms: largest deviation | pooled repr metrics: largest deviation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| healthy | bf16 | 8.9e-2 / 1.2e-1 | 0.9930 | 1.04 | 0.012 | 2.9e-3 (`std_loss_x`) | 2.0e-3 |
| healthy | fp16 | 2.0e-2 / 6.2e-2 | 0.9981 | 1.02 | 0.136 | 3.5e-4 (`std_loss_y`) | 2.0e-4 |
| collapsed, sim only | bf16 | 1.37e-1 / 1.38e-1 | 0.9912 | 2.83 | 0.998 | **4.8e-2** (`repr_loss`, signed +4.6e-2) | **1.2** (pooled std 4.8e-5 read as 1.0e-4; participation ratio 26.5 as 6.9) |
| collapsed, sim only | fp16 | 8.5e-3 / 8.6e-3 | 0.99996 | 2.82 | 0.994 | 1.7e-3 (`cov_loss_x`), `repr_loss` 6.7e-4 | 1.1e-2 |
| collapsed, full loss | bf16 | 5.9e-2 / 6.1e-2 | 0.9981 | 2.81 | 0.988 | 4.8e-2 (`repr_loss`), total loss 7.6e-5 | 1.2 |
| collapsed, full loss | fp16 | 3.5e-3 / 3.6e-3 | 0.999994 | 2.75 | 0.935 | 1.7e-3 (`cov_loss_x`), total loss 1.1e-6 | 1.1e-2 |

For scale: in the healthy state the gradients of two batches are uncorrelated (cosine -0.005,
`|g_i - mean| / |mean|` = 2.7), so an error of 2-9 % with independent direction per batch
disappears in the minibatch noise. In the collapsed state all batches give the same gradient
(cosine 1.000, spread 0.3-0.7 %), and the mixed-precision error is the same vector for every batch:
it does not average out. There bf16 changes the gradient by 6-14 % and the prediction loss by 5 %
in one direction, and the pooled statistics computed from bf16 activations are wrong by a factor
of two. fp16 has the same kind of systematic error, 16x smaller (0.35-0.85 %).

**The GradScaler's scale: headroom, not accuracy.** Upstream's loop divides the loss by the 32
accumulation steps before `backward()`, so with torch's default scale (65536) a micro-batch's
half-precision backward pass effectively runs at 2048 and many activation gradients underflow to
exactly zero. The table repeats the measurement with the loss divided by 32, as in training, for
four starting scales (`docs/perf/grad_bias_check_fp16-scales_2026-11-26.jsonl`); "zeros" is the
largest fraction of exactly-zero entries of an activation gradient in any layer.

| state | 65536 (torch default; before) | **65536 x 32 / 4 (default now)** | 65536 x 32 | 65536 x 32 x 16 |
| --- | --- | --- | --- | --- |
| initialisation: zeros / deviation / bias statistic | 100 % / 5.2e-4 / 2.35 | 98.7 % / 5.2e-4 / 2.34 | 74 % / **non-finite gradients** | 17 % / non-finite |
| healthy: zeros / deviation / bias statistic | 1.5 % / 2.02e-2 / 1.02 | 0.25 % / 2.02e-2 / 1.02 | 0.07 % / 2.02e-2 / 1.02 | 0.005 % / **non-finite** |
| collapsed, sim only | 100 % / 8.55e-3 / 2.82 | 100 % / 8.54e-3 / 2.82 | 99.9 % / 8.54e-3 / 2.82 | 48 % / 8.54e-3 / 2.82 |
| collapsed, full loss | 73 % / 3.49e-3 / 2.75 | 19.6 % / 3.48e-3 / 2.75 | 7.7 % / 3.49e-3 / 2.75 | 0.8 % / **non-finite** |

Two findings. (1) A larger scale removes the underflow, but the gradient error does **not** change:
its size, its cosine and its bias statistic are the same to three digits at every finite scale, in
every state. The exactly-zero entries are entries too small to matter for the total, and the
systematic fp16 error in the collapsed state is **not** caused by gradient underflow; what remains
is the half-precision rounding of the forward activations (the prediction loss itself, a forward
quantity, is off by +5.5e-4 on average and at most 6.7e-4 over the batches in the collapsed state). The scaler cannot remove it.
(2) The overflow limit is close: making up for the whole division (65536 x 32) gives non-finite
parameter gradients at initialisation, and a further factor 16 does so in the healthy and the
recovering state. `make_grad_scaler` therefore starts at 65536 x accumulation steps / 4 (finite in
all four states, eight times torch's default; `perf.amp_init_scale` overrides it) and keeps
torch's growth interval of 2000 clean updates. That is longer than a 30-epoch run (about 1500
updates), so the scale stays at its start value unless an overflow halves it. The measurements
above show a larger scale buys no gradient accuracy, so letting it climb would only cost skipped
updates; `perf.amp_growth_interval` changes this, and `perf/grad_scale` and
`perf/grad_scaler_skipped_steps` show what happened in a run.

An fp16 run was also interrupted and resumed on the real pipeline (`gb10_fast`, 2 accumulation
steps and a growth interval of 10 updates to make the scale move within 80 batches; logs
`logs/train_2026-11-26_17-5{3,4}-*.log`): the scale went 131072 -> 65536 (one skipped update in
the first 10, at the start-of-training gradient peak; this run used the earlier default 65536 x
accumulation steps) -> 131072 at the step-39 checkpoint; `--resume` restored scale 131072, growth
counter and the skipped-update count (1), the loss continued (18.7 at batch 20, 11.5 at 40, 9.7 at
70), the scale grew to 262144 with one more skipped update, and the run ended with exit status 0.

_Note added 2026-12-21: the probe rows of the following table were computed on 2026-11-26 with the
probe as it was then, which reported on the test split (see the note at the top of
[probing.md](probing.md))._

**Tier against seed, from trained weights.** Four continuations of the 4-epoch checkpoint
(encoder and predictor weights loaded, fresh optimizer, constant lr 3e-4, 809 batches = half an
epoch = 25 optimizer updates, then a full validation pass): `gb10_safe` and `gb10_fast` (fp16), each
with seeds 1 and 2 (the seed fixes data order and input noise; the same seed gives both tiers the
same batches). "Seed spread" is |seed 1 - seed 2| within a tier, "tier difference" is
|safe - fp16| at the same seed.

| metric (after the 809 batches) | safe s1 | safe s2 | fp16 s1 | fp16 s2 | seed spread (safe / fp16) | tier difference (s1 / s2) |
| --- | --- | --- | --- | --- | --- | --- |
| `val/loss` | 6.1899 | 6.1985 | 6.1899 | 6.1989 | 8.6e-3 / 9.0e-3 | 5.3e-5 / 4.0e-4 |
| `val/repr_loss` | 1.9085 | 1.9067 | 1.9081 | 1.9064 | 1.8e-3 / 1.7e-3 | 3.7e-4 / 2.6e-4 |
| `val/std_loss` | 0.011863 | 0.011758 | 0.011889 | 0.011768 | 1.1e-4 / 1.2e-4 | 2.6e-5 / 9.3e-6 |
| `val/cov_loss` | 0.94921 | 0.95740 | 0.94908 | 0.95767 | 8.2e-3 / 8.6e-3 | 1.3e-4 / 2.7e-4 |
| `repr/val_pooled/ctx/std_mean` | 0.078219 | 0.077824 | 0.078231 | 0.077829 | 4.0e-4 / 4.0e-4 | 1.2e-5 / 5.0e-6 |
| `repr/val_pooled/ctx/std_min` | 0.069583 | 0.067416 | 0.069549 | 0.067432 | 2.2e-3 / 2.1e-3 | 3.4e-5 / 1.6e-5 |
| `repr/val_pooled/ctx/erank` | 82.11 | 83.39 | 82.00 | 83.36 | 1.28 / 1.35 | 0.10 / 0.03 |
| `repr/val_pooled/ctx/pr` | 32.95 | 34.40 | 32.82 | 34.38 | 1.45 / 1.55 | 0.13 / 0.03 |
| `repr/val_pooled/pred/erank` | 39.58 | 39.94 | 39.56 | 39.94 | 0.36 / 0.38 | 0.02 / 0.002 |
| probe, ridge (mean): alpha / zeta R2 | 0.8655 / 0.4825 | 0.8627 / 0.4857 | 0.8654 / 0.4830 | 0.8630 / 0.4860 | 2.8e-3 / 3.2e-3 (safe) | 3.1e-4 / 5.1e-4 (largest) |
| probe, ridge (mean): mean R2 | 0.67396 | 0.67416 | 0.67420 | 0.67446 | 2.0e-4 / 2.6e-4 | 2.4e-4 / 3.0e-4 |
| probe, kNN (mean): mean R2 | 0.5849 | 0.5877 | 0.5841 | 0.5869 | 2.8e-3 / 2.8e-3 | 7.7e-4 / 8.1e-4 |
| probe, ridge (meanstd): zeta / mean R2 | 0.7437 / 0.8413 | 0.7544 / 0.8461 | 0.7438 / 0.8413 | 0.7549 / 0.8465 | 1.1e-2 / 4.8e-3 (safe) | 5.8e-4 / 3.7e-4 (largest) |
| probe, held-out combinations, ridge (mean): mean R2 | 0.4020 | 0.3983 | 0.4023 | 0.3981 | 3.7e-3 / 4.2e-3 | 3.3e-4 / 1.4e-4 |
| probe features: effective rank | 3.749 | 3.667 | 3.749 | 3.669 | 0.082 / 0.080 | 2.8e-4 / 2.8e-3 |

(Probes: clean inputs, `ft.num_epochs=5` for the upstream head, which is not used here; full table
in `docs/perf/tier_vs_seed_2026-11-26.txt`. The paired bootstrap of safe against fp16 at the same
seed gives differences of at most 0.001 in every R2.)

On every validation loss and pooled collapse statistic the tier difference is 4 to 200 times
smaller than the seed spread, and so it is on the probe, with one exception that is a tie: the
mean R2 of the mean-pooling ridge probe, where seed spread and tier difference are both 2-3e-4,
two orders of magnitude below what the probe resolves. Speed in these runs: 2.22 / 2.33 s/step (safe) against 0.62 s/step
(fp16), validation 170 s against 62-87 s; GradScaler scale 65536 throughout, no skipped update;
peak CPU zone 70.5 C, no guard freeze.

**What this supports.** `gb10_fast` is fp16. In the healthy regime its error is noise far below
minibatch noise and its training outcome is indistinguishable from the safe tier's at the level
of seed-to-seed variation (those four runs used the scaler's earlier start, torch's 65536; by the
table above the gradient error is the same at the current one). In a collapsed state its error is
systematic, below 1 % of the gradient, comes from the forward pass and is not removed by the
scaler; **no collapse or recovery trajectory was trained under fp16**, so for an experiment whose
result is *whether or when* a model collapses, fp16 is supported by the one-step measurements
above and not by an end-to-end comparison: run such experiments under `gb10_safe`, or confirm one
of them under both tiers first. `perf.amp=bf16` remains selectable but should not be used for this
project: 6-14 % systematic gradient error and wrong pooled diagnostics in the collapsed state.
The comparison above covers 25 optimizer updates at one learning rate, two seeds.


## What each option does (benchmark)

`scripts/bench_step.py time`: the real model and loss, synthetic inputs of the real shape, batch
8, forward + backward + optimizer step, 6 timed steps after 3 warm-up steps, `cuda.synchronize()`
around the timed region; 2026-11-26, torch 2.15.0+cu132, cuDNN 9.26. "Gradient deviation" is from
`bench_step.py onestep`: relative L2 difference of the full gradient to the reference path for one
real batch with the weights of the 4-epoch baseline checkpoint (the reference repeated: exactly 0).
In every row the GPU reported 611 MHz (median and maximum) and 8-14 W, as in the reference: no
variant made the clock or the power rise.

| variant | s/step | samples/s | speed-up | class | gradient deviation |
| --- | --- | --- | --- | --- | --- |
| reference | 3.312 | 2.42 | 1.00 | a | 0 |
| `cudnn_benchmark` | 3.308 | 2.42 | 1.00 | b | 0 (same algorithms chosen) |
| `channels_last` | 23.3 | 0.34 | 0.14 | b | not measured |
| `matmul_precision=high` (TF32 matmul) | 3.172 | 2.52 | 1.04 | c | 4.3e-4 |
| `cudnn_tf32=false` | 3.389 | 2.36 | 0.98 | c | 1.4e-3 |
| `amp=bf16` | 3.162 | 2.53 | 1.05 | c | not measured alone |
| `amp=fp16` (GradScaler) | 3.166 | 2.53 | 1.05 | c | not measured alone |
| `compile` | 2.959 | 2.70 | 1.12 | c | 3.1e-4 |
| **`depthwise3d=conv2d` (= gb10_safe)** | 2.285 | 3.50 | 1.45 | **b** | **2.4e-6** |
| ... + `cudnn_benchmark` | 2.178 | 3.67 | 1.52 | b | not measured |
| ... + `channels_last` | 2.341 | 3.42 | 1.41 | b | not measured |
| ... + `matmul_precision=high` | 2.002 | 4.00 | 1.65 | c | not measured |
| ... + `compile` | 1.675 | 4.78 | 1.98 | c | 3.1e-4 |
| ... group width 2 / 4 / all (fp32, TF32 conv) | 2.168 / 2.073 / 1.560 | 3.69 / 3.86 / 5.13 | 1.53 / 1.60 / 2.12 | c | - / 3.4e-4 / 3.7e-4 |
| ... + `amp=bf16` | 1.618 | 4.94 | 2.05 | c | 6.4e-2 |
| ... + `amp=fp16` | 1.530 | 5.23 | 2.17 | c | not measured |
| conv2d, group width 2 / 4 / 8 / all + `amp=bf16` | 1.365 / 1.089 / 1.219 / 1.101 | 5.86 / 7.35 / 6.56 / 7.26 | 2.43 / 3.04 / 2.72 / 3.01 | c | - / 6.5e-2 / - / - |
| conv2d, group width 4 + `amp=fp16` | 1.089 | 7.34 | 3.04 | c | 5.5e-3 |
| conv2d, width 4, bf16 + `channels_last` / + `matmul_precision=high` | 1.064 / 1.087 | 7.52 / 7.36 | 3.11 / 3.05 | c | not measured |
| **conv2d, width 4, bf16 + `compile` (= gb10_fast with `perf.amp=bf16`; fp16 has the same speed on the pipeline)** | 0.603 | 13.26 | 5.49 | **c** | **5.8e-2** |
| ... + `cudnn_benchmark` | 0.631 | 12.68 | 5.25 | c | not measured |
| conv2d, all channels in one group + `matmul_precision=high` (fp32 with TF32 everywhere) | 1.422 | 5.63 | 2.33 | c | not measured |

(That row was measured alone in its process, 8 timed steps. In the first sweep, in a process that had
already compiled two other variants and hit torch's recompilation limit, the same settings took
0.719 s/step. The `compile` (2.959) and conv2d + `compile` (1.675) rows come from that sweep and may be
pessimistic for the same reason.)

Reading the numbers:

- **The reference path is itself a TF32 computation.** PyTorch enables TF32 in cuDNN by default,
  and the ordinary convolutions of the model (stem, downsampling) use it: switching it off changes
  the gradient by 1.4e-3. Class b therefore means "the same arithmetic as the reference to fp32
  round-off", which is a tighter statement than the reference's own distance from exact fp32.
  `DepthwiseConv3dAs2d` runs its cuDNN calls with TF32 off in forward and backward (a custom
  autograd function; the flag is read when a kernel runs, and the backward kernels run later),
  because the native kernel it replaces is plain fp32. Without that the replacement would be a
  TF32 one (3e-4).
- **`compile` is class c by measurement**, not by construction: its gradient differs from eager mode
  by 3.1e-4, the size of a TF32 change (with `cudnn_tf32=false` the compiled and the eager path
  agreed to the three digits printed, which points at cuDNN choosing other algorithms for the
  compiled graph; not investigated further).
- **bf16 vs fp16**: equally fast in the fast configuration (0.624 vs 0.627 s/step on the pipeline);
  fp16 is 4-16x closer to the fp32 gradient depending on the state (table above). fp16 needs a
  GradScaler and can overflow where bf16 cannot; a skipped update halves the scale, which is logged
  per epoch (`perf/grad_scale`, `perf/grad_scaler_skipped_steps`).
- **Chaotic growth.** A one-step difference at round-off level does not stay there:
  `bench_step.py trace` trains 60 optimizer steps (batch 8, an update every step, real batches,
  from the seeded initialisation). The reference repeated is bit-identical (loss trace and final
  weights). gb10_safe: loss trace within 3.0e-4 relative (mean 4.5e-5), final weights differ by
  2.2 % of the distance the weights moved. The bf16 fast variant without / with compile: loss within 2.8e-3 /
  3.5e-3 (mean 6.6e-4 / 1.2e-3), final weights 7.8 % / 7.9 % of the update.
  For scale: the reference itself, started from initial weights multiplied by `1 + 1e-7 * N(0,1)`,
  drifts just as far as gb10_safe (loss within 5.7e-4, mean 6.4e-5; final weights 2.6 % of the
  update), so the safe tier's drift is the amplification of round-off, not a different computation.
  In the real pipeline (one update per 32 batches) the drift over 150 batches is far smaller, see the
  table above.

## Batch size, accumulation, loss, hooks, validation

- **Physical batch size is not a free speed-up, and it buys almost nothing here.** The VICReg
  variance / covariance terms are computed per physical batch (5 chunks of its 196 * B tokens), so
  `train.batch_size` changes the objective, not only the speed. Measured samples/s at batch
  8 / 16 / 32 / 64: reference 2.42 / 2.42 / 2.39 / not run (the 64 would need about 100 GB of the
  121 GB unified memory), gb10_safe 3.50 / 3.85 / 3.90 / not run, the bf16 fast variant without compile 7.35 /
  7.65 / 7.29 / 7.36, with compile 12.8 (pipeline) / 14.0 / 13.0 / 13.3 (benchmarked in bf16; fp16 not
  repeated at other batch sizes). Peak CUDA memory scales with
  the batch: 12.7 GB (fp32) and 6.0-7.7 GB (bf16) at 8, 50.6 / 25-31 GB at 32, 51-61 GB at 64 (bf16).
  The GPU is saturated at batch 8; keeping batch 8 x 32 accumulation costs nothing measurable (the
  optimizer step is 3 ms).
- **Loss**: 9 ms forward + backward for the VICReg loss on the (8, 128, 14, 14) embeddings, 0.3 % of
  the reference step. **Hooks**: a step with the tracker's forward hooks and gradient-norm hook
  took 3.306 s vs 3.317 s without (noise); the collapse diagnostics cost 0.35 s once per report.
- **Validation** (164 s per pass, 3 % of a reference epoch) is model forward time: 0.72 s per batch
  in the benchmark, 0.74 s in the run. `gb10_safe` does not speed it up (the native forward kernel
  is not the slow part: 0.75 s); bf16 does (0.42 s), bf16 + compile more (0.22 s; 98 s and 68 s per
  pass in the runs above). A larger validation batch would change the reported `val/*` losses for
  the same reason as above, so it is not offered.

## Tried, not useful

- `channels_last` (3D): sends the depthwise Conv3d to cuDNN's depthwise path, 7x slower than the
  native kernel (23.3 s/step); with the conv2d form it changes nothing.
- cuDNN autotuning (`cudnn_benchmark`): no effect on the reference, 5 % with the conv2d form, at the
  price of run-to-run reproducibility (the seeded reference is bit-reproducible on this machine).
- autocast alone (bf16 / fp16): 5 %; the native depthwise kernel does not get faster in half precision.
- A hand-written or batch-norm-based LayerNorm, FFT-based weight gradients for the depthwise conv,
  a hybrid of native forward and cuDNN backward: measured in isolation, slower or not worth a
  second replaced layer.
- `torch.compile` with `gb10_safe`: 1.675 s/step in the benchmark, but class c (see above) and the
  strict convolution has to stay outside the compiled graph, which splits it into many small ones.

The low GPU clock (611 of 3003 MHz, about 11 W, no throttle reason) is a machine-level condition
outside this repository; these settings multiply with whatever fixing it gains.

Reproduce: `scripts/thermal_guard.sh --log logs/guard_bench.log -- .venv/bin/python scripts/bench_step.py time|onestep|trace|profile|parts ...`
(`--help` lists the variants); raw rows are appended to `logs/bench_step.jsonl`. The measurements quoted
in this document are kept in `docs/perf/`: all benchmark rows of 2026-11-26 (the first sweep includes
three failed `channels_last` rows, a bug in the benchmark's model preparation that was fixed before the
later rows), the profiler tables, the `compare_runs.py` output for the pipeline runs, the gradient-bias
rows, the tier-vs-seed table, and the `probe_results.json` files behind [probing.md](probing.md).
