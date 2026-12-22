# Controlled model capacity scaling

> **Status at consolidation (2026-12-21).** This is the protocol as written on the branch
> `model-capacity-scaling`. The `configs/train_activematter_large_*.yaml` files and their test are on
> `main`; the three 30-epoch runs in wandb (`g24waz1c`, `b6mc7tkn`, `40gj4a8d`) were trained with
> these configs through the normal training entry point. `train_activematter_large_common.yaml` sets
> `wandb.mode: offline`. The modules `preventing_collapse.capacity*`, the launchers in `scripts/hpc/`,
> `configs/capacity_evaluation_protocol.json`, the execution commands and their tests, which the text
> below refers to, were not used by any logged run and stayed on the branch (`model-capacity-scaling`).

## Scope and provenance

Branch `model-capacity-scaling` starts at the requested unified repository reference
`8d32fc25511ba890207e57c42a2866e3fbfa040f` (`rmateusc/preventing-collapse`,
`integrate-spectral-regularizer`). New configs and opt-in modules implement the
experiment without editing existing Python training/model code or reference
configs. No unrelated branches, new objectives, variance-penalty mathematics,
extra datasets or pretrained models are introduced. No datasets were downloaded,
no GPU experiment was run, and no job was submitted during development.

The architecture/config increment and subsequent diagnostics/evaluation/launch
work are available together for manual review. Nothing is staged or committed by
the agent. The execution commands (`docs/model_capacity_scaling_execution.md`, on branch `model-capacity-scaling`, not in this tree) cover HPC,
recovery, protocol inventory, evaluation and W&B synchronization.

## Research question and hypotheses

Does a moderate width increase improve recovery of physical parameters, and how
do representation magnitude and dimensional collapse depend on capacity and
anti-collapse criterion? The owner reports reference spectral effective rank
127.93/128, participation ratio 127.86/128, context mean std 0.001722 (pooled
0.000112) and validation loss 1.100274, near the complete-collapse objective 1.1.
These results and the reported 12.32 GiB smoke peak were not independently
verified locally. A uniform spectrum at negligible variance does not establish
useful learning.

Hypotheses, not findings:

1. More capacity improves frozen regression if representation magnitude is maintained.
2. Additional latent dimensions introduce more opportunities for dimensional collapse.
3. High rank with negligible variance persists if the objective permits it.
4. Regularizers respond differently to architecture width.

The moderate 1.5× width change keeps residual depth and temporal/spatial geometry
fixed, isolating capacity without introducing a new architecture family.

## Architecture and exact counts

| Property | Reference | Expanded |
|---|---|---|
| Channels | `[16,32,64,128,128]` | `[24,48,96,192,192]` |
| Residual blocks | `[3,3,3,9,3]` | identical |
| Encoder parameters | 2,056,304 | 4,468,392 |
| Predictor parameters | 801,664 | 1,792,320 |
| Total parameters | 2,857,968 | 6,260,712 |
| Four-frame, 224×224 output | `B×128×14×14` | `B×192×14×14` |
| Mean-pooled / flattened width | 128 / 25,088 | 192 / 37,632 |

Counts come from instantiated modules, not the approximate 6.4M estimate. Both
models satisfy the strict <100M limit. Parameter ratio is approximately 2.191×.
`get_model_and_loss_cnn` already derives predictor dimensions from encoder widths.
The predictor expands channels internally 2× (256 → 384 for the larger model)
and returns the encoder's latent width with unchanged spatial size. LayerNorm and
depthwise groups already follow the configured widths. No duplicated model
classes or hardcoded-128 training repairs are needed.

## Configuration and objective controls

All four configs inherit `train_activematter_large_common.yaml`, which inherits
`train_activematter_fall26.yaml`. Shared changes are widths, explicit seed 42,
separate stable output roots and offline W&B identity/tags.

| Config suffix | Actual implementation | Coefficients |
|---|---|---|
| `large_vicreg` | supplied five-chunk VICReg | sim 2, std 40, cov 2 |
| `large_sigreg` | original `vicreg_loss_bcs`, selector `gaussian_matching` | sim 2, BCS 1, 1024 slices |
| `large_unregularized` | VICReg wrapper with penalties zero | sim 2, std 0, cov 0 |
| `large_spectral` | integrated `MultilevelSpectralLoss` | sim 2, variance 1, spectral 1, channel 1, sample 0.1 |

Spectral target variance is 1, relative epsilon 1e-6 and diagnostic interval 100,
exactly matching its reference config. Override
`train.spectral.variance_coeff=5.0` for a separate condition; the resolved config
name/output root distinguishes it. Selection depends on the independent stronger
variance experiment. Compare variance 5 only against reference-size variance 5;
never attribute simultaneous coefficient/width changes to capacity alone.

Original Gaussian matching reconstructs BCS each call, reusing projection step
zero, and projects flattened sample vectors. The available `origin/sigreg-fixes`
branch changes projection scheduling to persistent seeded directions. It is not
merged or substituted. Compare original Gaussian matching at both widths, or
review the correction separately and rerun both widths. Dedicated reference-size
Gaussian/unregularized configs are absent at this base: the settings above derive
from supplied fields and actual math, not verified completed runs. The
unregularized wrapper still computes unused statistics; only its weighted
prediction term contributes to the loss.

Preserved controls: Active Matter and existing splits, all 11 fields, four-frame
context, stride 1, 224 resolution, 30 epochs, microbatch 8, requested global batch
256, AdamW lr 1e-3 / decay 0.05 / betas (0.9,0.95), cosine schedule with requested
two-epoch warmup and min lr 1e-6, noise std 1, component checkpoints every two
epochs, one A100 and `perf=reference`. Native accumulation steps at batch zero and
has no explicit tail flush, so global batch 256 is a requested target rather than
a uniformly realized batch. The map-style path skips epoch-based warmup. These
inherited behaviors are unchanged and must be disclosed in comparisons.
Accumulation does not enlarge the regularizer's microbatch statistics.

All runs initialize independently from seed 42. Warm-start weights, field/subset
changes, truncated training, precision changes and altered core controls are
rejected by the capacity runner. Historical unseeded runs are not matched-seed
controls. For matched reference-size reruns, the same larger config can be used
with `model.dims=[16,32,64,128,128]` and a distinct reference run name/output root;
the capacity runner derives actual parameter/width tags dynamically.

## Diagnostics and comparison

`preventing_collapse.capacity` wraps the native resumable trainer. Detached hooks
record context, target and prediction statistics without drawing random numbers
or modifying gradients. Existing tracker statistics remain unchanged. Additional
diagnostics are written to each segment's `capacity-diagnostics.jsonl` and offline
W&B `capacity/...` metrics/histograms.

Each selected training/validation microbatch reports three levels: channel rows
`(BHW,C)`, flattened sample rows `(B,CHW)`, and pooled sample rows `(B,C)`.
Reports include observation/feature counts, attainable rank `min(n-1,d)`, absolute
and normalized effective rank and participation ratio, absolute covariance trace,
trace/d, mean/min feature std, largest eigenvalue share and eigenvalue arrays.
Feature correlations are reported for channel and pooled views. Wide flattened
views instead explicitly report correlations between centered observation
vectors; they do not claim a dense flattened-feature correlation calculation.

Flattened spectra use the small B×B Gram matrix, never a 37,632×37,632 matrix.
Validation channel/pooled statistics also accumulate exact first/second moments
over the full validation pass. Flattened sample spectra remain labeled per batch;
they are not mislabeled as an epoch-wide sample covariance. Batch 8 has sample
rank at most 7; full-resolution token-channel rank can attain 192. Training
diagnostics run every 100 batches and at each validation pass's first/periodic
batches; full validation moments are emitted at the end. Every segment restarts
the diagnostic sampling counter, and native spectral diagnostic-call state also
resets on recovery. Neither counter changes the objective.

Zero-trace rank is explicitly zero in the new diagnostics. Low empirical rank
under a small sample bound, residual covariance loss, or a high relative spectral
rank at tiny absolute variance is not evidence of useful/failed learning by
itself. Compare scale statistics and frozen validation MSE alongside normalized
rank, preserving diagnostic axes and sample counts.

## Frozen downstream evaluation

`preventing_collapse.capacity_eval` provides protocol inventory, frozen extraction,
validation-selected linear/kNN regression, explicit final test opt-in and matched
report comparison. Encoder construction follows the supplied architecture config;
strict loading supports both raw component weights and native resumable
checkpoints, with configuration checks for the latter. All encoder parameters
are frozen, extraction uses `no_grad`, and feature width is inferred dynamically.

The committed `configs/capacity_evaluation_protocol.json` is deliberately
**unconfirmed**. Formal extraction fails before opening HDF5 until evidence,
aggregation, preprocessing, explicit HDF5 alpha/zeta keys and actual split window
counts/ordered identity hashes are confirmed. Metadata inventory can inspect
actual keys/window identities without claiming protocol resolution. It cannot
resolve the assignment's 8,750/1,200/1,300 counts-to-context ambiguity by itself.
Do not force these numbers using arbitrary subsets. This implementation retains
four-frame reference windows; a different officially confirmed context requires a
separately reviewed implementation adjustment.

Frozen features use the same confirmed `mean` or `flatten` aggregation at both
widths, with deterministic noise-free inputs. Caches contain physical targets
read directly by verified HDF5 keys, split-aware file/object/window IDs, checkpoint
and protocol hashes, label hashes, feature shape and source file metadata. Keep
caches outside Git. Labels are z-scored using training population mean/std only;
optional feature standardization also fits only training data. A zero-variance
training target is rejected. The linear model is a single affine layer fitted by
closed-form ridge regression, selecting one penalty by arithmetic-mean validation
MSE over alpha/zeta. kNN selects k by the same validation metric. No MLP, attentive
pooling, backbone updates or test-guided selection are used. Existing primal/dual
ridge and chunked kNN solvers are reused. Large closed-form systems have an
explicit memory guard; flattened extraction/solving can still be expensive.

Test extraction/cache loading requires `--allow-test`; validation choices are
finalized before an opted-in test cache is opened. Evaluation reports record
per-target and arithmetic-mean standardized MSE, selected hyperparameters,
normalization statistics and provenance. Comparison rejects mismatched protocol,
sample identities, labels or aggregation; it permits the expected dimension
change. Test reports require an additional opt-in to compare and are never used
automatically to pick a checkpoint or configuration. Checkpoint selection across
epochs remains an owner validation-only decision.

## Memory, compute and execution limits

Many activation sizes grow 1.5×; dense channel-mixing work approximately 2.25×;
depthwise work approximately 1.5×. FP32 parameters, gradients and two Adam moments
occupy approximately 95.53 MiB versus 43.61 MiB, excluding temporaries. Early
spatiotemporal activations/autograd storage and convolution workspaces dominate
this small model's memory. Channel covariance storage grows 2.25×, flattened
features and original Gaussian projection storage 1.5×; sample Gram size remains
B×B. Detached diagnostics and validation moments add memory, transfer and
eigensolver overhead. The reported 12.32 GiB reference peak cannot be scaled
directly by parameter ratio. Even 18.48 GiB from a simplistic activation multiplier
is an illustration, not a measured estimate or proof of fit.

Using the owner's historical 9h35m VICReg allocation runtime only as a planning
anchor, a 1.5–2.25× workload multiplier gives roughly 14.4–21.6h before margin,
or 18–27h with 25% margin. This is not a measured wider-model runtime, and Gaussian
and spectral overheads can differ. The submission planner uses actual bounded
measurements instead of these illustrative numbers.

The new bounded harness runs the actual selected native criterion, all reference
numerics and microbatch 8, at least 34 train and two validation batches, preserving
full loader lengths for schedule construction. This crosses optimizer updates
and includes optimizer-state creation, gradient/loss finiteness checks, native
logging and extra diagnostics. It writes no resumable checkpoint for a partial
epoch. It samples diagnostics/reporting every ten batches for feasibility rather
than the full run's normal interval, conservatively including that overhead.
Reports contain peak allocated/reserved memory, actual GPU memory/name, full epoch
lengths, measured step times and source/configuration identity.

The existing generic benchmark always builds VICReg and remains unchanged: use
the new capacity harness for these comparisons. Full submission requires a
completed matching feasibility job, clean reviewed source, identical scientific
settings and a measured memory peak below 95% of GPU capacity. Recommended hours
use 30 × (full train batches × max post-startup train step + full validation batches ×
mean measured validation step), then 25% + one hour for checkpoint/I/O margin.
Two startup microsteps are excluded from the timing estimate, while all steps
contribute to memory peaks; the remaining steps include the update at index 32.
The estimate is conservative and uncertain; short validation does not exercise
full-epoch data/I/O variability. The owner must confirm the partition/allocation
bound; an estimate exceeding that bound is rejected. No fixed 14-hour assumption
is embedded. If OOM occurs, stop and review the smallest controlled adjustment;
no microbatch/precision/checkpointing changes happen automatically.

Stable output roots are locked against concurrent writers. Recovery validates
configuration, source revision and numerics. A fresh/requeued run with no
checkpoint restarts from seed; mismatches, orphaned checkpoint files or corruption
without the native previous-checkpoint fallback fail closed. Completed runs do
no work. Native recovery restores optimizer, scheduler, pending gradients and
counters, but not full RNG/data-loader order. Mid-epoch recovery rephases
accumulation and cannot promise an exact uninterrupted trajectory. Spectral
defaults to epoch-only recovery, losing work since the last completed epoch;
other criteria retain the reference 100-step recovery cadence. Slurm `--requeue`
allows requeue but does not ensure a scheduler/policy will trigger it. See the
execution sheet for explicit monitoring/requeue commands.

## Verification and remaining external evidence

Run the four added test modules with unittest, plus the existing resume, spectral
and tracking regressions described in the execution sheet. Checks cover both
parameter counts, full-resolution meta shapes, small actual synthetic CPU
forward/backward passes, all four native selectors, finite gradients, strict raw
and resumable encoder loading, sample Gram dimensions, scale/rank separation,
diagnostic RNG/output/gradient invariance, HDF5 key-order independence,
train-only normalization, test gates, matched comparison, recovery selection and
mocked Slurm/container argv. Existing recovery tests exercise optimizer/scheduler
and pending-gradient restoration. Shell syntax is checked. No synthetic values
are scientific results.

Local tests reuse CPU PyTorch 2.10.0 / torchvision 0.25.0 with temporary test-only
Hydra 1.3.8, OmegaConf 2.4.0, timm 1.0.31, einops 0.8.2, W&B 0.19.11 and The Well
1.2.0 imports. They do not reproduce the HPC environment. No existing environment
was rebuilt. Actual GPU fit/time, container/dependency versions, scheduler limits,
official evaluation-context/aggregation resolution and real HDF5 label semantics
still require owner execution/evidence. No curves, probe findings, checkpoints or
HPC results are claimed here.
