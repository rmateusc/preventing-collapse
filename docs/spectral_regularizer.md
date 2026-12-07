# Multilevel spectral regularization

The new objective is opt-in through `model.loss=multilevel_spectral`. It uses the
existing native encoder, predictor and prediction/target path, with gradients in
both branches. The shared trainer, tracking, seed, performance abstraction and
recovery remain authoritative. The only change in native `physics_jepa/train.py`
is an eight-line loss selector. Existing baseline functions are unchanged.

## Objective and representation axes

For a B,C,T,H,W representation, P=T*H*W and D=C*P. Center features over observations
and use unbiased covariance:

- Channel: reshape to (B*P,C); M=X^T X/(B*P-1), q=trace(M)/C,
  attainable rank r=min(B*P-1,C).
- Sample: reshape to (B,D); M=X X^T/((B-1)*D), q=trace(M),
  attainable rank r=min(B-1,D).

The sample Gram is only B-by-B and shares nonzero eigenvalues with feature covariance
scaled by 1/D. Both q values mean average variance per feature, in squared activation
units. The sample diagnostic trace restores original feature-covariance units D*q;
channel trace is C*q. The sample level uses flattened maps, not spatial pooling.
At B=8,C=128,P=196, matrices are 8-by-8 and 128-by-128, with ranks 7 and 128.
Gradient accumulation does not increase these microbatch observation counts.

Let t=trace(M), tau>0 and eps=epsilon_relative times the target trace
(C*tau for channels, tau for samples). Define:

```text
V = relu(1 - q/tau)^2
S = max(0, r*trace(M^2) - t^2) / ((r-1)*(t+eps)^2), for r>1
S = 0, for r=1
L = 2*MSE(prediction,target)
    + variance_coeff * [channel_weight*mean_views(V_channel)
                        + sample_weight*mean_views(V_sample)]
    + spectral_coeff * [channel_weight*mean_views(S_channel)
                        + sample_weight*mean_views(S_sample)]
```

Each mean averages prediction and target. Above epsilon, S approximates
(r/PR-1)/(r-1), where PR=t^2/trace(M^2). It is near zero for attainable isotropy
and near one for rank one. Trace products avoid eigenvalue backward entirely.
Repeated eigenvalues and structural rank deficiency do not require eigenvector
gradients. The clamp handles negative roundoff. Statistics run outside autocast
in float32, or float64 for reference tensors. Detached eigenvalue diagnostics run
only at the configured interval; none are required in each training backward.

Default coefficients are variance=1, spectral=1, channel=1, sample=0.1, tau=1,
epsilon_relative=1e-6. These are provisional hypotheses, not tuned values. The
small sample weight limits pressure to separate just eight samples; channel and
sample variation are complementary but may compete with useful physical structure.
Disable a coefficient or level weight for component ablations; weights are not
silently renormalized. Active levels report both raw penalties even when one
coefficient is zero; zero-weighted contributions are excluded from loss assembly.
Disabled levels skip ordinary-call statistics but retain detached diagnostics at
the reporting interval. See [controlled ablations](ablation_studies.md).

## Gradient and scientific limits

At exact centered collapse, X=0 and d(X^T X)/dX=0. The variance penalty is positive
but its representation gradient is zero. The shape penalty also has zero gradient.
This method cannot guarantee escape from exact collapse, nor create an exactly
missing direction through a first-order gradient. Near collapse, the floor gradient
is proportional to X. Below epsilon the shape term is suppressed, not evidence of
isotropy. Above the floor there is no scale ceiling.

Uniform shrinking reduces q quadratically while approximately preserving shape
until epsilon dominates. High normalized rank does not rule out vanishing absolute
variance. Rich spatial variation may coexist with identical samples. Neither
spectral isotropy nor healthy variance guarantees useful physical prediction.

Variance/covariance regularization and multiple representation levels have prior
art: [VICReg](https://arxiv.org/abs/2105.04906),
[whitening for SSL](https://arxiv.org/abs/2007.06346),
[VICRegL](https://arxiv.org/abs/2210.01571), and
[RankMe](https://arxiv.org/abs/2210.02885).
[SIGReg in LeJEPA](https://arxiv.org/abs/2511.08544) matches projected distributions;
this objective constrains second moments and does not imply Gaussianity. The
project contribution is the controlled scale-aware, rank-aware combination on
these physical JEPA axes, subject to experimental validation; no general novelty
or improvement claim is made. The quadratic form is selected over entropy/logdet
for finite matrix operations without singular spectral derivatives. It is less
sensitive to tiny missing directions and is deliberately suppressed below epsilon.

Per view, channel products cost O(B*P*C^2) and sample products O(B^2*D), with
O(C^2+B^2) matrix storage plus centered tensors/autograd buffers. There is no
D-by-D allocation. Eigenvalue reporting costs O(C^3+B^3) at its interval. Actual
GPU overhead and 30-epoch efficacy remain unmeasured.

## Configuration and commands

`configs/train_activematter_spectral.yaml` inherits Rafael's Fall 2026 configuration,
including architecture, optimizer, noise, four-frame context, 30 epochs, tracking
and reference performance mode. Only loss settings, run name, top-level seed 42
and epoch-only recovery cadence differ. Use the already established environment;
no dependency sync, install or baseline rerun is required by this port.

Inside an owner-allocated GPU job, from this repository with the existing data and
output environment variables set:

```bash
export WANDB_MODE=offline
# Same shared preflight, with no training:
python -m preventing_collapse.train configs/train_activematter_spectral.yaml --preflight
# Actual bounded native forward, loss, backward, updates and validation:
python -m preventing_collapse.spectral_sanity configs/train_activematter_spectral.yaml \
  --train-batches 34 --val-batches 2 train.report_every=10
```

Use the environment's Python (for example `.venv/bin/python`); if already using uv,
`uv run --no-sync python` can replace `python`. These commands do not submit jobs.
This port does not import the separate HPC branch or add a second Slurm framework.
Run only on authorized NYU Cloud Bursting allocation; do not execute GPU work on
this Mac or a login node. Existing data paths can be reused without downloading.

The sanity subclasses the shared trainer, retains full-loader length and the
30-epoch LR horizon, but bounds iteration and stops after the first truncated epoch.
At accumulation 32, native updates occur at batch indices 0 and 32. Reported raw
and weighted terms, first-batch prediction-map component gradient norms/cosines,
finite parameter gradients, elapsed train/validation time and peak CUDA allocation
provide a correctness check. Defaults and the normal training loop are untouched.
The extra gradient checks mean this is not a steady-state throughput benchmark.

Reference perf, scratch initialization, one GPU and positive bounds within the
available loaders are required. Warm starts and conflicting step limits/checkpoint
controls are rejected. Sanity never loads resume state and disables mid-epoch saves;
its epoch hook does not save a partial epoch as completed in last.pt. Native epoch
weight saving skips epoch zero. Offline tracker artifacts can still be produced.
Keep the sanity run separate from a scientific run; it is not a model checkpoint.

After the owner validates the sanity, the shared full-run command is:

```bash
python -m preventing_collapse.train configs/train_activematter_spectral.yaml
```

Run from scratch in a fresh experiment context; keep source/config/output identity
with the artifacts. Existing `--resume` behavior remains the shared implementation,
including its documented approximate replay and missing RNG restoration. This port
does not strengthen those guarantees. Coefficients require review of gradients,
not merely matching scalar loss magnitudes, before spending full-run GPU hours.

Optional later ablations use the same config and a fresh run name/output context:

```text
train.spectral.sample_weight=0
train.spectral.variance_coeff=0
train.spectral.spectral_coeff=0
```

## Integration delta record

| Capability | Decision in this port |
|---|---|
| Trainer, tracking and performance | Rafael's implementations retained; opt-in selector only. Sanity is reference-mode only. |
| Spectral objective | Distinct contribution ported to preventing_collapse/spectral.py and his config conventions. |
| Seeding/configuration | His top-level seed and inherited defaults retained; no second seeding path. |
| Checkpoint recovery | His implementation retained unchanged. RNG/loss state, stronger source/data checks and exclusive-writer gaps deferred. No second recovery engine. |
| Evaluation/probes/caches | His implementations retained unchanged. Validation-only development, explicit test gates, train-fitted target normalization and historical cache alignment gaps deferred; do not invoke all-split probing under the current test-access restriction. |
| Diagnostics/plots | Existing tracker retained. Loss-specific interval diagnostics added; wholesale frozen_eval and overlapping plots not imported. |
| HPC/environment | Existing interface retained; separate HPC branch and environment changes deferred. No new Slurm jobs or runner stack. |
| Gaussian matching | Current main behavior unchanged; separate SIGReg fixes deferred. Historical original-implementation results must not be relabeled corrected SIGReg. |
| Artifacts and results | No baseline files, caches, checkpoints or scientific results imported or regenerated. |

Base: Rafael main 466828f. Source of objective mathematics: Andrew's 12d5c50.
Histories are not merged. Native model/loss/dataset definitions and the shared
training/recovery/performance modules remain unchanged, apart from the selector.
Formal evaluation context/count/aggregation decisions remain separate scientific
work; this integration does not resolve them or authorize held-out test use.

## Validation

Run the complete shared suite in its existing environment:

```bash
python -m pytest tests -q
```

New tests cover covariance/Gram agreement, constant/near-zero/rank-deficient/repeated
spectra, scaling, coefficient isolation, autocast, finite gradients, native loss
selection and both gradient branches, inherited scientific config, and sanity
boundaries. The existing baseline equivalence and recovery tests remain authoritative.

On the current Mac, the shared suite cannot collect because `omegaconf` is absent;
`einops`, `wandb` and `timm` are also unavailable. No packages were installed. A
separate dependency-light check can run without the shared conftest's native imports:

```bash
python -m pytest --noconftest tests/test_spectral_loss.py tests/test_spectral_contracts.py -q
```

Local result: **24 passed** in 0.75 seconds, plus Python syntax compilation and
`git diff --check`. A preservation review confirmed that native trainer changes
are limited to the opt-in selector and that model/data, shared training/recovery,
performance, probes and environment definitions are unchanged.

This checks the mathematics and isolated actual method bodies using lightweight
config/tracker fixtures. It does not certify native imports, Hydra composition,
the full shared suite, real model/data, GPU execution or resume. Full integration
tests are provided in test_spectral_integration.py for the established environment.
Real GPU correctness, overhead and scientific results remain pending.
