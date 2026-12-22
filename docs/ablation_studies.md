# Controlled ablations of multilevel spectral regularization

> **Status at consolidation (2026-12-21).** This is the protocol as written on the branch
> `ablation-studies` (issue #2). The three configs `configs/train_activematter_spectral_*_only.yaml`
> and their tests are on `main`. In wandb (tag `ablation`) the three one-epoch smoke runs finished and
> none of the six 30-epoch attempts completed, so there is no ablation result. The launcher
> `scripts/run_spectral_ablation.sh` and its test stayed on the branch (`ablation-studies`, not in this tree): they call a job runner that
> is not in this repository. The runs were started with the `hpc/` scripts and the configs.

## Questions and hypotheses

The full spectral model combines prediction with variance preservation and spectral
uniformity on both channel and sample representations. These three single-factor
ablations test which components matter; they introduce no new criterion or model.
The owner reports that full-model training is in progress. Its weights, logs and
results are untouched. No ablation has been trained or evaluated by this change.

For each view, V=max(0,1-q/tau)^2 controls absolute mean per-feature covariance
variance. S=[r*trace(M^2)-trace(M)^2]/[(r-1)*(trace(M)+epsilon)^2], clamped below
at zero, controls spectral concentration for attainable rank r>1. See
[spectral_regularizer.md](spectral_regularizer.md) for covariance/Gram construction,
epsilon conventions and the r=1 case. Both view penalties are averaged:

```text
L = 2*MSE(prediction,target)
  + variance_coeff * (channel_weight*V_channel + sample_weight*V_sample)
  + spectral_coeff * (channel_weight*S_channel + sample_weight*S_sample)
```

No coefficient is renormalized after another is disabled.

| Condition | Question | Variance coeff | Spectral coeff | Channel weight | Sample weight |
|---|---|---:|---:|---:|---:|
| Full reference | Combined scale and shape control | 1 | 1 | 1 | 0.1 |
| A: channel-only | Does explicit sample geometry add value beyond channel geometry? | 1 | 1 | 1 | 0 |
| B: variance-only | Does a scale floor suffice without spectral uniformity? | 1 | 0 | 1 | 0.1 |
| C: spectral-only | Does spectral uniformity suffice without an absolute scale floor? | 0 | 1 | 1 | 0.1 |

Hypotheses, not results:

- A may retain diverse channel/spatial responses while samples become similar.
  Similar downstream results would instead suggest redundancy or an unhelpful sample
  constraint at microbatch size eight; small observed differences may also be noise.
- B may preserve scale but concentrate variance in a few directions. Similar shape
  and prediction performance would weaken the case for explicit spectral control.
  A trace floor alone does not preserve every coordinate's variance.
- C may have high normalized rank while absolute variance vanishes. Its shape term
  is approximately scale invariant above epsilon and is suppressed below epsilon;
  it is not an absolute anti-collapse constraint. Prediction or optimization may
  nevertheless sustain scale, so collapse is a possibility rather than a promised
  outcome. At representation level, matching constants give zero prediction and
  shape penalties, so the spectral-only loss retains a collapsed optimum.
  Both components have zero representation gradient at exact centered
  collapse and cannot guarantee escape from it.

Healthy geometry need not imply useful physical regression; harmful regularization
can improve rank while worsening prediction. A single pretraining seed supports a
controlled initial comparison, not a robust general performance claim.

## Configuration inheritance and isolation

All variants inherit `train_activematter_spectral.yaml`, which inherits the team's
Fall 2026 base. The only resolved differences from the full model are:

| File | Scientific difference | train.run_name | Output root relative to JEPA_OUT_PATH |
|---|---|---|---|
| train_activematter_spectral_channel_only.yaml | train.spectral.sample_weight: 0.1 -> 0.0 | multilevel-spectral-channel-only | ablations/channel-only |
| train_activematter_spectral_variance_only.yaml | train.spectral.spectral_coeff: 1.0 -> 0.0 | multilevel-spectral-variance-only | ablations/variance-only |
| train_activematter_spectral_spectral_only.yaml | train.spectral.variance_coeff: 1.0 -> 0.0 | multilevel-spectral-spectral-only | ablations/spectral-only |

Prediction coefficient 2, variance target 1, seed 42, dataset/splits/preprocessing,
four-frame context, 30 epochs, batch 8, target global batch 256, AdamW/lr/decay,
noise, cosine scheduling, precision/performance, checkpoint cadence and tracking
are inherited unchanged. No warm-start paths are set. First launches initialize
independently from scratch; restart is only continuation of that same ablation.
These checks establish agreement with the tracked full config, not the unseen live
run artifact. Compare the full model's saved resolved config before launching;
if its command used scientific overrides, stop and mirror those controls explicitly
across all ablations rather than silently comparing different settings.
The loss has no trainable parameters, so model parameter count is unchanged from
the full model; the established architecture must remain below the strict 100M
limit. Physical labels do not enter encoder training. No dataset, model, trainer,
probe, recovery engine or performance code is changed here.

The regularizer needed two small ablation fixes:

1. Zero-coefficient terms are excluded from objective assembly instead of computing
   `0 * raw`. This prevents a nonfinite disabled raw term entering loss/backward.
   Weighted contributions are exact disconnected zeros; their raw values are
   detached and retain their distinct names for inspection.
2. Disabled levels retain raw variance/shape and trace/rank diagnostics at the
   existing diagnostic interval under no_grad. They incur no regularization
   gradients, and ordinary calls still skip disabled levels entirely. Too few
   observations or a disabled-level diagnostic eigensolver failure is reported as
   `*_diagnostics_unavailable=1`; absent measurements are not fabricated as zero.

Enabled-level raw and weighted values keep their existing names. A raw penalty is
not a weighted objective contribution. Matrix/eigenvalue reporting follows the
existing interval rather than every step. With all reference coefficients enabled,
loss values and gradients match reference 8d32fc2 bit for bit on synthetic tests.
Existing baseline functions are untouched. Updating files in an active job's source
checkout is avoided below by using a dedicated worktree.

## Local checks and manual Git actions

Changed files:

| Files | Purpose |
|---|---|
| Three configs listed above | One changed coefficient and distinct experiment metadata each |
| preventing_collapse/spectral.py | Hard exclusion of disabled contributions; detached interval diagnostics for disabled levels |
| tests/test_spectral_loss.py | Update disabled-level expectations while retaining prior mathematics tests |
| tests/test_spectral_ablations.py | Component/gradient isolation, nonfinite disabled values, diagnostics, stability and exact reference regression |
| tests/test_spectral_ablation_configs.py | Structural inheritance/drift/path checks and real Hydra composition checks when available |
| tests/test_ablation_launcher.py | Mocked runner, independent paths, source pin, concurrency lock, discovery and failure propagation |
| tests/test_ablation_resume_contracts.py | Existing resolver's no-checkpoint error, previous fallback, mismatch and finished-run behavior |
| scripts/run_spectral_ablation.sh | Small host payload reusing the original runner and shared native training/resume CLI |
| docs/ablation_studies.md | Research controls, execution/recovery and comparison procedure |
| docs/spectral_regularizer.md | Keep the existing objective guide consistent with disabled-level reporting |

On the Mac, native dependencies remain absent; actual Hydra composition and the
shared full suite cannot run here. Structural PyYAML checks do not certify Hydra
interpolation. The real composition tests are supplied and skip explicitly when
Hydra/OmegaConf are unavailable. No dependencies were installed. Dependency-light
checks use the actual loss and isolated shared resolver bodies plus mocked host
commands, not a real container/Slurm/GPU execution. Local result: **64 passed,
3 skipped** in 5.37 seconds for the dependency-light command below. The three
skips are real Hydra composition tests. Shared full-suite collection stops at
missing omegaconf. Python compilation, shell syntax and whitespace checks pass.

```bash
python -m pytest --noconftest \
  tests/test_spectral_loss.py tests/test_spectral_contracts.py \
  tests/test_spectral_ablations.py tests/test_spectral_ablation_configs.py \
  tests/test_ablation_launcher.py tests/test_ablation_resume_contracts.py -q
bash -n scripts/run_spectral_ablation.sh
git diff --check
# In the already established team environment, also run:
python -m pytest tests -q
```

Before owner execution, review and manually commit/push from the local shared repo:

```bash
git status --short --branch
git diff -- preventing_collapse/spectral.py tests/test_spectral_loss.py
# Read the new files before staging; untracked files are absent from ordinary git diff.
git add -- configs/train_activematter_spectral_channel_only.yaml
git add -- configs/train_activematter_spectral_variance_only.yaml
git add -- configs/train_activematter_spectral_spectral_only.yaml
git add -- preventing_collapse/spectral.py
git add -- tests/test_spectral_loss.py
git add -- tests/test_spectral_ablations.py
git add -- tests/test_spectral_ablation_configs.py
git add -- tests/test_ablation_launcher.py
git add -- tests/test_ablation_resume_contracts.py
git add -- scripts/run_spectral_ablation.sh
git add -- docs/ablation_studies.md
git add -- docs/spectral_regularizer.md
git diff --cached --check
git diff --cached --stat
git diff --cached
git commit -m "feat: add controlled spectral regularization ablations"
git push -u origin ablation-studies
```

No agent staging, commit, push, merge, PR or training submission is performed.

## HPC checkout and campaign preparation

Use the existing dataset, image, read-only overlay, container runner and submission
helper. Do not synchronize/install dependencies or rebuild the environment. In a
fresh HPC login session, after manually pushing, create a dedicated worktree so
the currently training full spectral model retains its original source checkout:

```bash
export PROJECT_ROOT="/scratch/$USER/dl_project"
export TEAM_REPO="$PROJECT_ROOT/preventing-collapse"
export REPO_ROOT="$PROJECT_ROOT/preventing-collapse-ablations"
export HPC_HELPERS="$PROJECT_ROOT/physical-representation-learning/scripts/hpc"
export THE_WELL_DATA_DIR="$PROJECT_ROOT/data"
export CONTAINER_IMAGE="/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif"
export CONTAINER_OVERLAY="$PROJECT_ROOT/env/dl_project.ext3"
export WANDB_MODE=offline

git -C "$TEAM_REPO" fetch origin ablation-studies
# One-time creation; do not overwrite an existing path or branch.
git -C "$TEAM_REPO" worktree add -b hpc-ablation-studies "$REPO_ROOT" origin/ablation-studies
cd "$REPO_ROOT"
git status --short --branch
git log -1 --oneline

# Stable campaign identity. Choose a new suffix for any genuinely new experiment.
export ABLATION_ROOT="$PROJECT_ROOT/ablation_studies/seed42-v1"
mkdir -p "$PROJECT_ROOT/ablation_studies"
mkdir "$ABLATION_ROOT"
mkdir -p "$ABLATION_ROOT/logs"
git rev-parse HEAD > "$ABLATION_ROOT/source-revision.txt"
printf '%s\n' "$REPO_ROOT" > "$ABLATION_ROOT/repository.txt"
```

`mkdir "$ABLATION_ROOT"` intentionally fails if that campaign already exists:
for recovery restore the existing path, do not initialize another campaign. The
job payload exports a shared checkpoint parent, per-condition W&B paths and unique
names/groups, plus the existing cache/data roots. Explicit condition names/groups
prevent inherited WANDB_NAME or WANDB_RUN_GROUP from conflating experiments. Each config appends its unique ablation output suffix.
Optional existing environment variables for image/overlay are passed through the
old runner. No private tokens or large artifacts belong in Git.

Run the shared CPU tests in an allocation before launching experiments:

```bash
srun --account=ds_ga_1008_002-2026fa --partition=n2c48m24 \
  --cpus-per-task=4 --mem=16G --time=00:20:00 --export=ALL \
  bash "$HPC_HELPERS/run_container.sh" --cpu -- python -m pytest tests -q
```

If dependencies or configuration checks fail, stop and inspect the error; do not
repair or mutate a live overlay automatically. The inherited shared --preflight
requires CUDA, so it is not a CPU-login-only check. No evaluation/test split is
opened by these synthetic tests.

## Three independent parallel submissions

Execute only after reviewing the CPU results. These are three separate jobs, each
requesting one A100, four CPU cores, 32 GB and 14 hours. They may run concurrently
if the allocation/quota and scheduler allow. There is no inter-job dependency.

```bash
cd "$REPO_ROOT"
for condition in channel-only variance-only spectral-only; do
  printf -v command '%q ' bash "$REPO_ROOT/scripts/run_spectral_ablation.sh" "$condition"
  bash "$HPC_HELPERS/job_control.sh" submit "$ABLATION_ROOT/jobs/$condition" -- \
    --job-name="ablate-$condition" \
    --account=ds_ga_1008_002-2026fa --partition=c12m85-a100-1 \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=32G \
    --time=14:00:00 --requeue --export=ALL \
    --output="$ABLATION_ROOT/logs/${condition}_%j.out" \
    --error="$ABLATION_ROOT/logs/${condition}_%j.err" \
    --wrap="$command"
done
```

The payload receives the same ABLATION_ROOT on Slurm restart. It pins the clean
Git revision on each condition's first launch and checks it on later attempts.
An advisory host flock prevents two cooperating payloads writing the same
condition; the three conditions have independent locks. Shared-filesystem flock
behavior requires HPC validation. The old runner is called directly: the old
experiment.sbatch wrapper would look for runner files in the new repo and is not
used. The payload propagates container failures to Slurm and never submits jobs.

The source checkout must remain on the recorded committed revision throughout the
campaign. If code changes are required, assess scientific comparability and use a
new campaign; do not bypass the source check. Keep the full model's environment,
allocation and artifacts unchanged while submitting these jobs.

## Recovery behavior and commands

Slurm `--requeue` permits restart under applicable policy; it does not restore
training itself or guarantee all preemptions will requeue.

The payload implements only discovery policy, using the team's existing recovery:

- If last.pt or last.prev.pt exists in the condition's output tree, invoke the same
  native CLI with `--resume auto`. The shared resolver checks run name/config,
  rejects a completed or incompatible experiment and falls back to last.prev.pt
  when the latest file is unreadable. Corrupt state without a usable previous
  checkpoint fails; it is not silently replaced by scratch initialization.
- If no durable checkpoint exists, omit --resume. This is required because the
  team's --resume auto errors on an empty output tree. A preemption before the
  first successful epoch checkpoint repeats that initial epoch from scratch.
  An incomplete last.pt.tmp is never loaded. Unexpected component weights without
  durable recovery state fail for inspection instead of silently restarting.
- Each ablation inherits epoch-only recovery. Saves include models, optimizer,
  scheduler position, accumulated gradients, tracker counters and applicable AMP
  scaler state. Native accumulation/scheduler behavior is preserved. RNG and
  persistent-worker states are not saved by this implementation, and no exact
  continuation guarantee is added. Resume is approximate.
- A normal interruption loses the unfinished epoch plus validation/save work since
  the last durable boundary. Fallback to a previous checkpoint can lose another
  epoch. Continued attempts can write new timestamped run directories and new
  offline W&B segments; retain all of them as one condition's history.

From a fresh session, restore variables without creating new campaign directories:

```bash
export PROJECT_ROOT="/scratch/$USER/dl_project"
export ABLATION_ROOT="$PROJECT_ROOT/ablation_studies/seed42-v1"
export REPO_ROOT
REPO_ROOT=$(cat "$ABLATION_ROOT/repository.txt")
export HPC_HELPERS="$PROJECT_ROOT/physical-representation-learning/scripts/hpc"
cd "$REPO_ROOT"

for condition in channel-only variance-only spectral-only; do
  job=$(cat "$ABLATION_ROOT/jobs/$condition/job_id")
  echo "$condition: $job"
  squeue -j "$job"
  sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,AllocTRES,MaxRSS
  tail -n 30 "$ABLATION_ROOT/logs/${condition}_${job}.out"
  tail -n 20 "$ABLATION_ROOT/logs/${condition}_${job}.err"
done

# Owner-requested requeue, only after checking that job's current state/policy:
condition=channel-only
job=$(cat "$ABLATION_ROOT/jobs/$condition/job_id")
scontrol requeue "$job"
```

If a job has terminated and needs a replacement allocation rather than requeue,
use a fresh submission record, preserving source, campaign and condition:

```bash
condition=channel-only
printf -v command '%q ' bash "$REPO_ROOT/scripts/run_spectral_ablation.sh" "$condition"
bash "$HPC_HELPERS/job_control.sh" submit "$ABLATION_ROOT/jobs/${condition}-replacement-1" -- \
  --job-name="ablate-$condition" \
  --account=ds_ga_1008_002-2026fa --partition=c12m85-a100-1 \
  --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --mem=32G \
  --time=14:00:00 --requeue --export=ALL \
  --output="$ABLATION_ROOT/logs/${condition}_%j.out" \
  --error="$ABLATION_ROOT/logs/${condition}_%j.err" --wrap="$command"
```

Record replacement IDs too; do not overwrite original job records. Original
preempted allocations may remain failed even when a replacement finishes; verify
the final successful segment and retain every earlier failure in accounting. Inspect the
resume message and actual fallback path. Never pass --resume-ignore-config or
load full-model/baseline weights to force an ablation restart.

## Finding and retaining results

After restoring the fresh-session variables above:

```bash
for condition in channel-only variance-only spectral-only; do
  # This checks the original job; also check every replacement record if used.
  bash "$HPC_HELPERS/job_control.sh" require-completed "$ABLATION_ROOT/jobs/$condition"
  find "$ABLATION_ROOT/checkpoints/ablations/$condition" -type f \
    \( -name 'ConvEncoder_29.pth' -o -name 'ConvPredictor_29.pth' \
       -o -name last.pt -o -name last.prev.pt -o -name config.yaml \) -print
  find "$ABLATION_ROOT/$condition" -type d -name 'offline-run-*' -print
done
```

Suffix 29 means the thirtieth epoch. Do not treat last.pt as an encoder-only file.
Identify the final run directory using completion logs and checkpoint metadata,
not merely the newest filename. Earlier epoch component checkpoints are normally
zero-based 1,3,...,29; retain duplicates/replayed epochs and record which trajectory
segment is selected. Hash final component weights with sha256sum before comparison.
Keep source/configs/logs/offline histories and all allocation accounting with each
condition. Checkpoint files and raw logs remain outside tracked repository files.

For a small retained inventory, without copying large weights or overwriting a
previous collection:

```bash
REPORT_DIR=$(mktemp -d "$ABLATION_ROOT/review-XXXXXXXX")
find "$ABLATION_ROOT/checkpoints" -type f -name 'ConvEncoder_29.pth' \
  -exec sha256sum {} + > "$REPORT_DIR/final-encoder-hashes.txt"
cp "$ABLATION_ROOT/source-revision.txt" "$REPORT_DIR/source-revision.txt"
for record in "$ABLATION_ROOT"/jobs/*; do
  [[ -f "$record/job_id" ]] || continue
  job=$(cat "$record/job_id")
  sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,AllocTRES,MaxRSS \
    > "$REPORT_DIR/$(basename "$record")-accounting.txt"
done
printf '%s\n' "$REPORT_DIR"
```

## Evaluation and interpretation

Use one explicitly recorded train/validation protocol for the full spectral model,
all three ablations and any comparable baselines. Verify ordered sample/window IDs,
target names/order/values, preprocessing, noise policy, context, feature aggregation,
checkpoint identity and shard lineage. Do not force the assignment's stated counts
by arbitrary subsets; the counts-to-four-frame mapping and formal aggregation remain
unresolved. Existing preliminary 32-example distributed results form a separate,
nonformal comparison until sample alignment and probe settings are verified.

Use frozen encoders only, no labels in representation learning, and only Active
Matter. Fit target normalization and fitted feature preprocessing on training data;
select linear/kNN hyperparameters and checkpoints using validation. Report normalized
MSE separately for alpha and zeta plus the declared aggregate and training-mean
reference. Verify physical parameter names against actual HDF5 scalar keys. A
single linear regression layer and kNN are allowed; no MLP, attentive head or
end-to-end finetuning. Keep performance/precision and selected probe budgets fixed.

The current shared probe CLI automatically reads test data and performs additional
held-out regrouping. Do not invoke it for these development comparisons. This
ablation increment does not repair or silently replace that evaluation protocol.
Use existing verified train/valid artifacts or a separately reviewed validation-only
extraction/evaluation path built from the shared probe primitives. Their Standardizer
is training-fitted, but the existing encoder label path has historical fixed target
constants; training-fitted physical-target normalization must be established before
calling its output the prescribed standardized MSE. Do not relabel R2 or test-based
scores as validation MSE. No test data is used for selection/tuning here.

For identical raw maps, compare both axes explicitly:

| Quantity | Comparison rule |
|---|---|
| Absolute variance and covariance trace | Report mean per-feature variance plus unnormalized trace; identify centering and ddof. Channel maps use positions as observations; sample maps flatten per example. |
| Effective and normalized effective rank | Use covariance eigenvalue entropy exp(H), normalized by attainable rank min(n-1,d). Keep observation counts/caps fixed; covariance and singular-value entropy are different definitions. |
| Participation ratio | trace(C)^2 / sum(lambda^2); zero-trace cases need an explicit undefined/zero convention and flag. |
| Eigenspectrum and leading share | Use common scale/axes and report lambda_max/trace when trace>0. Scale-free shape alone cannot detect complete collapse. |
| Cumulative explained variance | Report fixed thresholds such as 90%, with the attainable-rank limit and the same sampling/normalization. |
| Checkpoint evolution | Use matched completed epoch indices and deterministic validation identities. Include scale and shape, not only rank; disclose replayed segments. |
| Frozen probes | Identical training/validation samples, aggregation, training-fitted normalization and optimization/selection budgets. Report alpha/zeta MSE and reference predictor. |
| Runtime and memory | Sum running allocation time across original and failed/requeued/replacement segments without double-counting job/step accounting; retain requested resources and actual timestamps. Take peak device memory across segments from tracker/CUDA records; Slurm MaxRSS is host memory. |

Training microbatch rank is at most seven at sample level; evaluation on 32 examples
has an attainable sample rank of at most 31. Neither limit is evidence of learned
collapse. Complete/variance collapse concerns negligible absolute variation;
dimensional collapse concerns concentration in few directions relative to the
attainable rank. High normalized effective rank at negligible variance is not
success. Diagnostics over correlated spatial tokens are not independent physical
simulation samples. PCA or spectral separation does not establish target usefulness.

## Compute and remaining limits

Three simultaneous jobs request three A100s, twelve CPU cores and 96 GB host memory.
The initial wall-time envelope is up to 42 GPU-hours (3 x 14) per successful set of
allocations; interruption/recovery and replacement allocations can increase total
compute. Owner-reported historical baselines took roughly 9–10 hours each, but new
objective overhead and ablation runtimes are unmeasured. Disabled-level interval
diagnostics still have some cost. Check allocation capacity and the remaining course
GPU budget before submission; no runtime prediction is claimed as measured evidence.

The tests certify local synthetic algebra and host command policy only. Actual Hydra
composition, full environment integration, shared-filesystem locks/durability,
Slurm requeue policy, GPU overhead and scientific outcomes require owner execution.
No training findings, weights, curves or physical regression results are fabricated.
