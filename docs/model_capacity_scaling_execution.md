# Model capacity scaling execution sheet

These commands are for the owner to execute. Development did not connect to HPC,
submit jobs, run GPU checks or synchronize W&B. Use the existing image, read-only
overlay and dependencies; never run setup/install commands for this experiment.

## Local review

The isolated worktree is `/private/tmp/model-capacity-scaling`. Its source is based
on `8d32fc25511ba890207e57c42a2866e3fbfa040f`. Review/stage/commit manually before
moving reviewed source to the HPC unified checkout. The scripts require clean
source and pin recovery/feasibility to the recorded revision. No push, merge or PR
is performed by the agent.

```bash
cd /private/tmp/model-capacity-scaling
python -m unittest discover -s tests -p test_model_capacity_scaling.py -v
python -m unittest discover -s tests -p 'test_capacity_*.py' -v
python -m pytest -q tests/test_resume.py tests/test_spectral_integration.py tests/test_tracking.py tests/test_spectral_loss.py
bash -n scripts/hpc/capacity.sbatch scripts/hpc/submit_capacity.sh
python -m preventing_collapse.capacity configs/train_activematter_large_spectral.yaml --describe
```

On the development Mac the tests used `PYTHONPATH=/private/tmp/capacity-test-deps`
and the existing Anaconda `python`. That temporary dependency path is not an HPC
dependency instruction. Offline W&B regression tests need a permitted local
socket/cache; sandbox restrictions can prevent those service tests.

## Existing HPC environment and preflight

In an owner-authorized NYU session, after making the reviewed revision available
in the existing unified repository:

```bash
set -euo pipefail
export PROJECT_ROOT="/scratch/$USER/dl_project"
export REPO_ROOT="$PROJECT_ROOT/preventing-collapse"
export THE_WELL_DATA_DIR="$PROJECT_ROOT/data"
export WANDB_MODE=offline
export WANDB_ENTITY=preventing-collapse
export WANDB_PROJECT=experiment
export CAPACITY_ROOT="$PROJECT_ROOT/experiments/capacity-v1"
cd "$REPO_ROOT"
git branch --show-current
git rev-parse HEAD
git status --short
export CAPACITY_RUNNER="$PROJECT_ROOT/physical-representation-learning/scripts/hpc/run_container.sh"
export CAPACITY_HELPER="$PROJECT_ROOT/physical-representation-learning/scripts/hpc/job_control.sh"
scontrol show partition c12m85-a100-1
bash "$CAPACITY_RUNNER" --cpu -- python -m preventing_collapse.capacity configs/train_activematter_large_spectral.yaml --describe
```

The runner's existing defaults select the course Singularity image and
`$PROJECT_ROOT/env/dl_project.ext3:ro`, sourcing `/ext3/env.sh`. Preserve known
`CONTAINER_IMAGE` / `CONTAINER_OVERLAY` overrides if the actual environment uses
different paths. Preserve the existing supplemental dependency `PYTHONPATH`; if
that path is supplied separately in your environment, export it as
`SUPPLEMENTAL_PYTHONPATH` and these wrappers prepend it. Its physical location was
not supplied/verified locally, so this sheet does not invent one. The `--describe`
check imports only the CPU model/config path and does not validate all native
runtime dependencies. Feasibility validates those in the actual GPU environment.

Use a fresh `CAPACITY_ROOT` for each reviewed experiment series. The checkpoint,
W&B and Slurm artifacts stay under this external scratch root, outside Git.

## Four independent feasibility submissions

Each requests one A100, account `ds_ga_1008_002-2026fa`, partition
`c12m85-a100-1`, 4 CPUs, 64 GB host RAM, `--requeue` and 30 minutes. Host RAM is an
allocation resource, not a training/numerics change. Commands create separate
submission records and output roots; the existing helper rejects reused records.

```bash
bash scripts/hpc/submit_capacity.sh vicreg feasibility "$CAPACITY_ROOT/vicreg-feasibility"
bash scripts/hpc/submit_capacity.sh sigreg feasibility "$CAPACITY_ROOT/sigreg-feasibility"
bash scripts/hpc/submit_capacity.sh unregularized feasibility "$CAPACITY_ROOT/unregularized-feasibility"
bash scripts/hpc/submit_capacity.sh spectral feasibility "$CAPACITY_ROOT/spectral-var1-feasibility"
```

Each run measures 34 training microbatches and two validation batches at batch 8,
full resolution, reference precision and the actual criterion. The full 30-epoch
schedule horizon is preserved. Outputs include `feasibility.json`, offline W&B,
diagnostic JSONL and Slurm logs; partial epochs do not write `last.pt`. If a
feasibility job is interrupted it must be reviewed and rerun in a new record,
rather than treating a partial run as a completed measurement. The exclusive
report file prevents overwriting a successful measurement after requeue.

Before full training inspect each report and logs. Confirm finite values,
appropriate utilization, memory headroom and a credible estimated horizon. OOM
fails without changing the microbatch, precision or activation strategy.

## Four independent full submissions

Set `CAPACITY_MAX_HOURS` to a positive numeric bound you have confirmed against
partition/QOS/course allocation policy (the code cannot independently verify that
policy). Do not copy an unverified 14-hour limit. The planner computes each job's
actual requested hours from its matching completed feasibility report and rejects
an estimate above your bound. It also rejects different source/scientific
settings, dirty source, insufficient measurements or <5% measured GPU headroom.
An estimate is not a measured full-training runtime; review its conservatism and
your remaining GPU-hour budget before these commands.

```bash
: "${CAPACITY_MAX_HOURS:?Export the confirmed partition/allocation limit in hours}"
bash scripts/hpc/submit_capacity.sh vicreg full "$CAPACITY_ROOT/vicreg-full" "$CAPACITY_ROOT/vicreg-feasibility/feasibility.json" "$CAPACITY_MAX_HOURS"
bash scripts/hpc/submit_capacity.sh sigreg full "$CAPACITY_ROOT/sigreg-full" "$CAPACITY_ROOT/sigreg-feasibility/feasibility.json" "$CAPACITY_MAX_HOURS"
bash scripts/hpc/submit_capacity.sh unregularized full "$CAPACITY_ROOT/unregularized-full" "$CAPACITY_ROOT/unregularized-feasibility/feasibility.json" "$CAPACITY_MAX_HOURS"
bash scripts/hpc/submit_capacity.sh spectral full "$CAPACITY_ROOT/spectral-var1-full" "$CAPACITY_ROOT/spectral-var1-feasibility/feasibility.json" "$CAPACITY_MAX_HOURS"
```

For the independent variance-5 condition, only after its scientific selection:

```bash
CAPACITY_VARIANCE=5.0 bash scripts/hpc/submit_capacity.sh spectral feasibility "$CAPACITY_ROOT/spectral-var5-feasibility"
# After that job completes and its report is reviewed:
CAPACITY_VARIANCE=5.0 bash scripts/hpc/submit_capacity.sh spectral full "$CAPACITY_ROOT/spectral-var5-full" "$CAPACITY_ROOT/spectral-var5-feasibility/feasibility.json" "$CAPACITY_MAX_HOURS"
```

Keep reference variance-5 and larger variance-5 comparisons separate from the
default variance-1 pair. None of the larger runs load reference weights.

For matched reference-width retraining, use a separately recorded owner allocation
and the same capacity runner/config with overrides such as:

```bash
# Inside an owner-allocated job through the existing runner, for example VICReg:
bash "$CAPACITY_RUNNER" -- python -m preventing_collapse.capacity configs/train_activematter_large_vicreg.yaml \
  'model.dims=[16,32,64,128,128]' train.run_name=reference-vicreg-seed42 \
  "out_path=$CAPACITY_ROOT/reference-vicreg/outputs" --recover
```

The supplied Slurm submission wrapper intentionally targets the four requested
larger configs. Prepare a separate recorded allocation and bounded check before
reference reruns; do not launch the command on a login node. Historical unseeded
or differently implemented baselines do not establish a controlled matched pair.

## Monitoring and recovery

Each record contains `submission/job_id`, the exact submission argv/response,
`slurm-<jobid>.out/.err`, `outputs/<native run timestamp>/...`, and `wandb/`.

```bash
squeue -u "$USER"
capacity_job=$(cat "$CAPACITY_ROOT/vicreg-full/submission/job_id")
sacct -X -j "$capacity_job" --format=JobID,State,Elapsed,Timelimit,AllocTRES,ExitCode
tail -f "$CAPACITY_ROOT/vicreg-full/slurm-$capacity_job.out"
bash "$CAPACITY_HELPER" require-completed "$CAPACITY_ROOT/vicreg-full/submission"
# Only if requeue is appropriate for this interrupted job/state:
scontrol requeue "$capacity_job"
```

Requeue reuses `EXPERIMENT_DIR` and `--recover`. No checkpoint yet means a fresh
seed-42 restart; an existing valid checkpoint resumes with native previous-file
fallback if needed. Invalid/mismatched state fails rather than silently restarting.
Completed 30-epoch runs exit without additional training. Do not change code or
configuration between segments. `--requeue` does not implement signal-triggered
saving or automatically guarantee time-limit retries. Native resume lacks full
RNG/data-order restoration; mid-epoch continuation is approximate. Spectral uses
epoch checkpoints only; other criteria preserve 100-step recovery saves. Review
duplicate/replayed segments when plotting trajectories or counting GPU time.

## Protocol inventory and frozen evaluation

Metadata inventory is not formal extraction and cannot resolve the official
counts/context ambiguity. For train/validation, in the existing environment:

```bash
for split in train val; do
  bash "$CAPACITY_RUNNER" --cpu -- python -m preventing_collapse.capacity_eval inventory \
    --config configs/train_activematter_large_vicreg.yaml \
    --dataset-root "$THE_WELL_DATA_DIR" --split "$split"
done
```

Inspect actual HDF5 keys and establish their physical meaning; key existence
alone is insufficient. Copy `configs/capacity_evaluation_protocol.json` to an
external reviewed protocol file. Resolve the official four-frame count mapping,
aggregation and preprocessing; enter actual counts and ordered identity hashes,
confirmed alpha/zeta scalar keys, evidence and `confirmed=true`. The template
remains unconfirmed in Git. Any test metadata inspection also requires explicit
`--allow-test`; do not use test labels/features to settle model choices.

Once the protocol is confirmed, choose a validation-selected checkpoint and
allocate the extraction compute explicitly. Set `CAPACITY_PROTOCOL`,
`CAPACITY_CHECKPOINT` and `CAPACITY_CACHE` to actual external paths. Example for
the larger VICReg model, **inside the authorized allocation**:

```bash
: "${CAPACITY_PROTOCOL:?Set the reviewed confirmed protocol JSON path}"
: "${CAPACITY_CHECKPOINT:?Set the actual validation-selected checkpoint path}"
: "${CAPACITY_CACHE:?Set a fresh external cache/result directory}"
for split in train val; do
  bash "$CAPACITY_RUNNER" -- python -m preventing_collapse.capacity_eval extract \
    --config configs/train_activematter_large_vicreg.yaml --checkpoint "$CAPACITY_CHECKPOINT" \
    --dataset-root "$THE_WELL_DATA_DIR" --protocol "$CAPACITY_PROTOCOL" \
    --split "$split" --output "$CAPACITY_CACHE/$split.npz"
done
bash "$CAPACITY_RUNNER" --cpu -- python -m preventing_collapse.capacity_eval evaluate \
  --train "$CAPACITY_CACHE/train.npz" --val "$CAPACITY_CACHE/val.npz" \
  --protocol "$CAPACITY_PROTOCOL" --output "$CAPACITY_CACHE/validation.json"
```

Use the matching config for each other criterion/checkpoint. For reference-width
checkpoints supply a reviewed config with the original widths; strict loading
rejects width mismatches. Checkpoint choice must use validation only. Compare
validation reports from identical protocol/sample identities:

```bash
bash "$CAPACITY_RUNNER" --cpu -- python -m preventing_collapse.capacity_eval compare \
  "$CAPACITY_CACHE/validation.json" /actual/reference/cache/validation.json
```

Only after all model/checkpoint/hyperparameter choices are fixed, explicit final
test extraction and scoring can be requested with `--allow-test` on both commands:

```bash
bash "$CAPACITY_RUNNER" -- python -m preventing_collapse.capacity_eval extract \
  --config configs/train_activematter_large_vicreg.yaml --checkpoint "$CAPACITY_CHECKPOINT" \
  --dataset-root "$THE_WELL_DATA_DIR" --protocol "$CAPACITY_PROTOCOL" \
  --split test --allow-test --output "$CAPACITY_CACHE/test.npz"
bash "$CAPACITY_RUNNER" --cpu -- python -m preventing_collapse.capacity_eval evaluate \
  --train "$CAPACITY_CACHE/train.npz" --val "$CAPACITY_CACHE/val.npz" \
  --test "$CAPACITY_CACHE/test.npz" --allow-test \
  --protocol "$CAPACITY_PROTOCOL" --output "$CAPACITY_CACHE/final-test.json"
```

The evaluator reselects deterministically on validation before reading the final
test cache, never on test MSE. Compare final reports only with explicit
`compare --allow-test`. No test access occurred during implementation.

## Offline W&B synchronization

Run names/tags identify actual width, latent dimension, exact parameter count,
criterion, coefficients and seed. Feasibility names have a distinct suffix.
Resumed segments create separate offline runs in the same native experiment
group, preserving counters. The destination is `preventing-collapse/experiment`.
Use the existing authentication mechanism; no credentials belong in repository
files. In an authorized environment with network access, after completion:

```bash
find "$CAPACITY_ROOT" -type d -name 'offline-run-*' -print
# Repeat for each actual completed offline directory printed above:
bash "$CAPACITY_RUNNER" --cpu -- wandb sync --entity preventing-collapse --project experiment \
  /actual/experiment/wandb/offline-run-TIMESTAMP-ID
```

W&B synchronization is an explicit owner action, separate from training. Review
all resumed segments and Slurm accounting rather than treating each segment as a
new independent experiment or omitting failed allocation hours.
