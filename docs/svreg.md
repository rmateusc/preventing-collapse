# SVReg

Code: `preventing_collapse/svreg.py` (`SVRegLoss`). Config: `configs/train_activematter_svreg.yaml`.
Tests: `tests/test_svreg.py`. Tracking issue: #4.

## Definition

Ren et al. 2026, "The Content-Geometry Tradeoff in World Models" (arXiv 2611.35007), Eq. 1:

    R_SVReg(z) = E_u[ max(0, 1 - std_t(z_t . u))^2 ],   u ~ Unif(S^{r-1})

A one-sided, squared floor on the standard deviation of the latent along random unit directions.
`std_t` is taken over the estimation sample. The term is added to the JEPA prediction loss with
weight lambda, with no stop-gradient:

    loss = sim_coeff * mse(pred, target) + coeff * R

Restricting `u` to the coordinate axes gives an element-wise floor, a squared form of VICReg's
variance term (`directions: axes`).

## Choices that are ours, not the paper's

The paper does not state these; they are implementation decisions of this project.

- **Number of directions**: 256 per call (`num_directions`), Gaussian vectors normalized to unit
  norm, redrawn on every training call. One draw is shared by the pred and target branches and by
  both levels.
- **Epsilon**: `std = sqrt(var + eps)` with `eps = 1e-4`, as upstream's VICReg does. It keeps the
  gradient finite when a projection has exactly zero variance. Consequence: the largest value of
  the penalty is `(target_std - sqrt(eps))^2 = 0.9801`, not 1.
- **Variance estimator**: rows centered over the estimation sample, unbiased (N - 1).
- **What a row is** (`level`):
  - `tokens`: every position of every sample, `(B*T*H*W, C)`. The view upstream's VICReg uses.
  - `pooled`: the per-sample mean over `(T, H, W)`, `(B, C)`. The estimation sample is the batch.
  - `both`: `token_weight * R_tokens + pooled_weight * R_pooled`. The weights are not renormalized.
- **Branches** (`apply_to`): `both` averages R of the predictor output and of the target embedding;
  `pred` / `target` use one.
- **Validation directions**: whenever grad is disabled, the directions come from a fresh generator
  with a fixed seed (`EVAL_SEED` in the module, independent of `seed`). Validation values are
  therefore computed with the same directions at every epoch and in every run, and validation does
  not advance the training direction stream.
- **Precision**: the loss runs in float32 with autocast disabled.

## Config keys (`train.svreg`)

| key | default | meaning |
| --- | --- | --- |
| `coeff` | 10.0 | lambda, the weight of R in the total |
| `level` | `pooled` | `tokens`, `pooled` or `both` |
| `token_weight`, `pooled_weight` | 1.0, 1.0 | weights of the two levels, used by `level: both` only |
| `num_directions` | 256 | random directions per call |
| `directions` | `random` | `random`, or `axes` (the C coordinate axes; ignores `num_directions`) |
| `target_std` | 1.0 | the floor |
| `eps` | 1e-4 | added to the variance inside the square root |
| `apply_to` | `both` | `both`, `target` or `pred` |

Also used: `train.sim_coeff` (weight of the prediction term) and the top-level `seed` (seeds the
direction stream; `null` is treated as 0). The loss is selected with `model.loss: svreg`.

All `train.svreg.*` keys are part of the run identity in `preventing_collapse/resume.py`:
`--resume` refuses a checkpoint written with different values.

## Logged quantities

Each appears as `train/<name>` and `val/<name>`, averaged over the reporting window.

| name | meaning |
| --- | --- |
| `loss` | `sim_coeff * repr_loss + coeff * svreg_loss`; the quantity that is backpropagated |
| `repr_loss` | unweighted `mse(pred, target)` |
| `svreg_loss` | unweighted R: the single level's R, or the weighted sum for `level: both` |
| `svreg_loss_tokens`, `svreg_loss_pooled` | R of one level, mean over the selected branches. Only the active levels are logged |
| `svreg_std_tokens`, `svreg_std_pooled` | diagnostic, no gradient: the projected standard deviation (without eps) averaged over directions and branches. Compare with `target_std` |

`svreg_std_*` is a mean over directions: it can sit at or above the floor while some directions
are still below it (then `svreg_loss_*` is still positive).

**Do not read the pooled validation values as a collapse signal.** The validation loader is not
shuffled and its index is ordered by file, trajectory and start frame (`physics_jepa/data.py`,
`_build_index` and `get_val_dataloader`), so a validation batch of 8 holds adjacent windows of one
trajectory. Their pooled vectors are nearly identical: `val/svreg_loss_pooled`,
`val/svreg_std_pooled` and the `val/loss` that includes them look collapsed even for a healthy
encoder. Use `repr/val_pooled/*` instead (statistics over the pooled vectors of the whole
validation set, `preventing_collapse/tracking.py`). The training loader is shuffled over all
windows of all trajectories (`get_train_dataloader`, `shuffle=True`; with DDP a shuffling
`DistributedSampler`), so a training batch of 8 mixes trajectories and `train/svreg_*_pooled`
does not have this problem.

## Known limits

- **Exact collapse is a stationary point.** If all rows are identical, the centered rows are zero
  and the gradient of any function of the variance is zero; eps makes it 0 instead of NaN. Close
  to collapse (projected std well below `sqrt(eps) = 0.01`) the gradient is proportional to the
  spread itself, so the spread grows geometrically rather than at a constant rate.
- **Pooled level: 8 rows.** With `batch_size: 8` the pooled std is estimated from 8 samples per
  micro-batch. The estimate is noisy, and a squared hinge of a noisy std is biased upward:
  `svreg_loss_pooled` stays positive for a representation whose true std along every direction
  equals the target, and the optimum of the batch objective lies above the nominal floor.
  For 8 Gaussian rows: R is about 0.04 at exactly the target and about 0.005 at 1.5 times the
  target.
- **`target_std: 1.0` at the pooled level is a large demand.** Token-level variance is the
  between-sample variance plus the variance within a sample; `pooled` puts the floor on the
  between-sample part alone. Under VICReg (token std held near 1) the pooled std was about 0.08
  (`repr/val_pooled/ctx/std_mean`, tier-against-seed table in `docs/performance.md`): a floor of 1.0 on the per-sample means
  asks the between-sample variance to grow from about 1 % of the token variance to most of it.
  `target_std` is the knob (`pool-t03-l10` / `both-t03-l10` in `hpc/submit_svreg.sh` use 0.3).
- **Gradient accumulation does not pool statistics.** The trainer accumulates gradients over
  several micro-batches (32 with the reference config), but each call sees one micro-batch; the
  effective estimation sample is the micro-batch, not the global batch.
- **DDP.** Statistics are local to each rank; there is no all-reduce. Every rank seeds its
  generator with the same `seed`, so all ranks use the same directions.
- **Resume.** The generator state is not checkpointed. After `--resume` the direction stream
  restarts from `seed`, so a resumed run does not see the same directions as an uninterrupted one.
- **Random directions in high dimension.** 256 directions in 128 dimensions is a Monte Carlo
  estimate of the expectation; a deficient subspace of low dimension contributes little to the
  projected variance of a random direction.

## Slow SVReg (branch `slow-svreg`)

Why: the issue-#4 runs met the floor by scale and kept 1.6-2 clip dimensions (pooled erank), and RankMe did not
track the probe across them (Spearman -0.07 with ridge, -0.33 with kNN over 9 runs; the highest RankMe, 103,
was the completely collapsed `pool-l1`). The paper itself reports low effective dimension for SVReg and names
its weakness: it drops slow, hard-to-predict content. alpha and zeta are constant within a simulation, the
slowest content there is. Its fix is Slow SVReg (Sec. 3). Two changes, `configs/train_activematter_slow_svreg.yaml`:

- **Slow channels** (`slow_dims: 16`, `slow_coeff: 1.0`): the last 16 of 128 channels get
  `R_slow = E||b_tgt - b_ctx||^2 / (2 tr Var(b))` on the clip vectors (mean over T, H, W) of the context
  window and of the next window. Scale-free: it cannot be lowered by shrinking b. The floor still covers all
  128 channels. `slow_loss_free` logs the same ratio for the other 112 channels, for comparison.
  The paper's Table 6 gives the slowness weight as "1/lambda" and its Fig. 5 / App. C.6 use beta = 1 at
  lambda = 10; we use a fixed `slow_coeff: 1.0` for every lambda (with 1/lambda, lambda = 100 would get 0.01).
  The gated residual predictor (Eq. 3) is not implemented.
- **32 clips per micro-batch** (`train.batch_size: 32`, global batch still 256, 8 accumulation steps): the
  floor's std is estimated over 32 rows instead of 8 (the paper: 32-64). Same number of optimizer updates.

The trainer passes the context embedding to the loss only when `loss_fn.uses_context` (upstream `pred_fn`
and the `perf` forward path). `slow_dims: 0` is exactly the plain SVReg above.

Runs: `scripts/slow_svreg_pipeline.sh` (smoke, screen lambda 10 / 100 at 6 epochs, the better one at 30 epochs,
development-mode probes only; summary in `logs/slow-svreg/summary.md`).
