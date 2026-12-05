# Owner-executed distributed HPC smoke-test workflow

## Evidence and authorization

[The validation follow-up](hpc_validation_followup.md) records owner-reported success at `b80126a`: 82 HPC tests passed, real data/alpha-zeta ordering worked, and job 58771 extracted finite 32×25,088 float32 train/valid caches. Those leading caches had constant targets from single trajectories. Job 58792 was accepted with 16G but pending when reported; execution/peak memory is not established.

The following are **new owner-executed commands**, prepared but not run by the agent. First manually review/commit/push this combined A/B increment. No autonomous HPC access, dependency installation, job submission, GPU use, test-set access or encoder training is authorized. Use OOD/Jupyter Bash terminals; run Python work in an authorized CPU allocation. Preserve all existing leading caches and baseline artifacts. Functional smoke scores are not scientific findings.

## Stage 1 — Synchronize and validate

On the local checkout after manual commit, record `git rev-parse HEAD` and push the reviewed branch yourself. In the HPC Bash shell, set existing paths and create a unique scratch run root:

```bash
export PROJECT_ROOT="/scratch/$USER/dl_project"
export REPO_ROOT="$PROJECT_ROOT/physical-representation-learning"
export RUN_DIR="$PROJECT_ROOT/checkpoints/vicreg_full/active_matter-4frames-cnn-jepa-vicreg-full_2026-12-04_17-24-27"
export EXPECTED_REV='PASTE_FULL_REVIEWED_REVISION'
export BASELINE_CHECKSUMS='SET_TO_EXISTING_VERIFIED_BASELINE_CHECKSUM_MANIFEST'
mkdir -p "$PROJECT_ROOT/evaluation" "$PROJECT_ROOT/logs"
export CHECK_ROOT
CHECK_ROOT=$(mktemp -d "$PROJECT_ROOT/evaluation/distributed-smoke-XXXXXXXX")
export CONTROL="$REPO_ROOT/scripts/hpc/job_control.sh"
printf 'Preserve this run root: %s\n' "$CHECK_ROOT"
```

Use the previously verified checksum file, not a newly invented reference. If its location is unknown, find it or retrieve the prior recorded hashes before claiming preservation. Absolute entries work directly; relative entries should refer to the run directory. Then:

```bash
(
  set -euo pipefail
  cd "$REPO_ROOT"
  git status --short --branch
  test -z "$(git status --porcelain)"
  git fetch origin probes-diagnostics
  git switch probes-diagnostics
  git merge --ff-only origin/probes-diagnostics
  test "$(git branch --show-current)" = probes-diagnostics
  test "$(git rev-parse HEAD)" = "$EXPECTED_REV"
  git diff --exit-code bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db -- physics_jepa/
  test -r "$RUN_DIR/ConvEncoder_29.pth"
  test -r "$RUN_DIR/ConvEncoder_1.pth"
  test -r "$RUN_DIR/config.yaml"
  test -r "$PROJECT_ROOT/env/dl_project.ext3"
  test -d "$PROJECT_ROOT/data/active_matter/data/train"
  test -d "$PROJECT_ROOT/data/active_matter/data/valid"
  test -r "$BASELINE_CHECKSUMS"
  (cd "$RUN_DIR"; sha256sum --check "$BASELINE_CHECKSUMS")
  cp -n "$BASELINE_CHECKSUMS" "$CHECK_ROOT/baseline-artifacts.sha256"
  git rev-parse HEAD > "$CHECK_ROOT/source-revision.txt"
  bash -n jobs/diagnose.sbatch jobs/evaluate.sbatch jobs/experiment.sbatch scripts/hpc/job_control.sh scripts/hpc/run_container.sh
  bash scripts/hpc/run_container.sh --cpu -- python -m unittest discover -s tests -q
  bash scripts/hpc/run_container.sh --cpu -- python -m frozen_eval.evaluate --help
  bash scripts/hpc/run_container.sh --cpu -- python -m frozen_eval.diagnose --help
  bash scripts/hpc/run_container.sh --cpu -- python -m frozen_eval.inspect_cache --help
  bash scripts/hpc/run_container.sh --cpu -- python -c 'import sys,torch,numpy,matplotlib; print(sys.version,torch.__version__,numpy.__version__,matplotlib.__version__)'
  bash scripts/hpc/run_container.sh --cpu -- python -c 'import sys; from frozen_eval.encoder import load_config; c=load_config(sys.argv[1]); assert c["dataset"]["num_frames"]==4; print(c["model"],c["dataset"])' "$RUN_DIR/config.yaml"
)
```

Stop on any failure; do not reset edits, repair checkpoints, change architecture or downgrade packages. Existing HPC Matplotlib is owner-reported installed without upgrading dependencies. Export actual versions/image identity using [the environment guide](hpc_environment.md). The local tests used Python 3.9.6, PyTorch 2.8.0 without CUDA, NumPy 2.0.2 and Matplotlib 3.9.4; rerun on the supplied Python 3.11.18 / torch 2.8.0+cu126 / NumPy 2.4.6 / Matplotlib 3.11.2 stack. Inspect scratch quota in addition to `df -h`.

## Submission/completion gates used below

`job_control.sh submit NEW_RECORD_DIR -- ...` invokes `sbatch --parsable`, validates its response, and publishes `job_id` only on success. It refuses existing record directories. Error/response logs remain without a job_id on failure. It does not submit another job automatically. `require-completed` refuses absent IDs, pending/failed jobs, nonzero exits, or missing/ambiguous accounting. A pending gate is expected: wait and inspect accounting, then rerun that stage; never bypass it with an empty or guessed ID.

Each submission block is a fail-fast subshell. No `--dependency` is fabricated and downstream stages require the actual upstream completion record. Success in submitting is not success in executing. Keep this shell's CHECK_ROOT or restore its printed value later; do not reuse older output paths.

## Stage 2 — Fresh distributed final-checkpoint extraction

Create a scratch-only functional protocol; this does not approve formal flattening/counts:

```bash
(
  set -euo pipefail
  set -o noclobber
  cat > "$CHECK_ROOT/smoke_protocol.json" <<'JSON'
{
  "context_frames": 4,
  "stride": 1,
  "resolution": 224,
  "aggregation": "flatten",
  "status": "unresolved",
  "reference": "distributed functional smoke only; formal evaluation unresolved",
  "expected_counts": null
}
JSON
  bash "$CONTROL" submit "$CHECK_ROOT/jobs/extract-29" -- \
    --export=ALL --partition=c12m85-a100-1 --gres=gpu:1 --mem=32G \
    --cpus-per-task=4 --time=00:15:00 --job-name=distributed-extract-29 \
    --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
    "$REPO_ROOT/jobs/evaluate.sbatch" --mode extract \
    --checkpoint "$RUN_DIR/ConvEncoder_29.pth" --config "$RUN_DIR/config.yaml" \
    --dataset-root "$PROJECT_ROOT/data/active_matter" --protocol "$CHECK_ROOT/smoke_protocol.json" \
    --cache-root "$CHECK_ROOT/cache-29" --output-dir "$CHECK_ROOT/extraction-29" \
    --device cuda:0 --batch-size 4 --aggregation flatten \
    --smoke-limit 32 --smoke-sampling distributed --seed 42
)
```

Requested: one A100, initial 15 minutes, 32 train/32 valid, original trained encoder and saved four-frame config. Dataset/encoder weights are never changed. Identity hashing still scans split files even for a small smoke subset; initialization may dominate. Preserve job 58771's existing leading extraction paths. If protocol creation succeeds but submission fails, inspect the failure and use a fresh run root for a clean repeat; do not overwrite partial records.

## Stage 3 — Inspect caches before regression

After Stage 2 completes, use a CPU allocation:

```bash
(
  set -euo pipefail
  bash "$CONTROL" require-completed "$CHECK_ROOT/jobs/extract-29"
  bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- python -m frozen_eval.inspect_cache \
    --cache-index "$CHECK_ROOT/extraction-29/cache_index.json" \
    --smoke-limit 32 --smoke-sampling distributed --seed 42 \
    --output-json "$CHECK_ROOT/cache-inspection.json"
  bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- python - "$CHECK_ROOT/cache-inspection.json" <<'PY'
import json, sys
report=json.load(open(sys.argv[1]))
for split, item in report.items():
    sampling=item['sampling']; diversity=sampling['target_diversity']
    assert item['embedding_shape']==[32,25088], item['embedding_shape']
    assert item['embedding_dtype']=='float32' and item['all_values_finite']
    assert sampling['strategy']=='distributed' and sampling['seed']==42
    assert diversity['both_targets_vary'], diversity
    assert all(diversity['population_std'][key]>0 for key in ('alpha','zeta'))
    print(split, json.dumps(item, indent=2))
PY
  (set -o noclobber; printf '%s\n' "$EXPECTED_REV" > "$CHECK_ROOT/cache-inspection.passed")
)
```

The JSON contains shape/dtype, finite checks, unique physical pairs and per-target value counts, means/population stds, represented trajectories, original indices, sample IDs, trajectory IDs, source sampling and both embedding-variability statistics. Confirm both regression targets vary and selections are distributed. If diversity is insufficient, inspect the explicit warnings and source availability; do not claim meaningful normalization/performance. Values remain functional checks, not evidence of physical information or collapse.

The report file is exclusive. To repeat inspection, choose a new output filename. The runner's log headers do not contaminate this JSON file.

## Stage 4 — CPU regression probes (16G)

```bash
(
  set -euo pipefail
  bash "$CONTROL" require-completed "$CHECK_ROOT/jobs/extract-29"
  test -r "$CHECK_ROOT/cache-inspection.passed"
  bash "$CONTROL" submit "$CHECK_ROOT/jobs/probes" -- \
    --export=ALL --partition=n2c48m24 --gres=none --mem=16G --cpus-per-task=4 \
    --time=00:15:00 --job-name=distributed-probe-smoke \
    --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
    "$REPO_ROOT/jobs/evaluate.sbatch" --cpu --mode both \
    --cache-index "$CHECK_ROOT/extraction-29/cache_index.json" --output-dir "$CHECK_ROOT/probes" \
    --device cpu --smoke-limit 32 --smoke-sampling distributed --seed 42 \
    --linear-epochs 3 --linear-warmup-epochs 0 --knn-neighbors 1 5
)
```

This reuses cached embeddings, fits a single linear layer for three epochs, selects kNN on validation, uses training-only target normalization and includes the training-mean reference. Inspect `selection.json`, both prescribed metric CSVs, reference CSV and `evaluation_manifest.json`. No encoder update or test access occurs. A nonzero target variance makes these useful functional checks, not scientific performance estimates.

## Stage 5 — CPU diagnostics/PCA (16G)

```bash
(
  set -euo pipefail
  bash "$CONTROL" require-completed "$CHECK_ROOT/jobs/extract-29"
  test -r "$CHECK_ROOT/cache-inspection.passed"
  bash "$CONTROL" submit "$CHECK_ROOT/jobs/diagnostics" -- \
    --export=ALL --partition=n2c48m24 --gres=none --mem=16G --cpus-per-task=4 \
    --time=00:15:00 --job-name=distributed-diagnostic-smoke \
    --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
    "$REPO_ROOT/jobs/diagnose.sbatch" \
    --cache-index "$CHECK_ROOT/extraction-29/cache_index.json" --output-dir "$CHECK_ROOT/diagnostics" \
    --split valid --levels sample channel --smoke-limit 32 --smoke-sampling distributed --seed 42 \
    --max-spectral-matrix-dim 128 --max-spectral-observations 32 \
    --statistics-batch-size 4 --plot-samples 32 --heatmap-features 16 --parameter-plots --pca-fit-samples 32
)
```

Check eigenvalues, effective rank, participation ratio, pairwise summaries, standard deviations, figures and PCA fit metadata. PCA fits only training embeddings; both named parameters color validation plots. Sample and channel axes remain distinct. Sample centered covariance rank is at most 31 for 32 samples. Channel observation counts include correlated positions. Undefined values must be explicit nulls, not NaN/Inf. A completed run and acceptable MaxRSS still need to be established; 16G submission acceptance alone proves neither.

## Stage 6 — Reuse final cache, extract only epoch 1, diagnose on CPU

The existing harness supports this cleanly through two cache indexes. Do not re-extract epoch 29:

```bash
(
  set -euo pipefail
  bash "$CONTROL" require-completed "$CHECK_ROOT/jobs/extract-29"
  bash "$CONTROL" submit "$CHECK_ROOT/jobs/extract-1" -- \
    --export=ALL --partition=c12m85-a100-1 --gres=gpu:1 --mem=32G --cpus-per-task=4 \
    --time=00:15:00 --job-name=distributed-extract-1 \
    --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
    "$REPO_ROOT/jobs/evaluate.sbatch" --mode extract \
    --checkpoint "$RUN_DIR/ConvEncoder_1.pth" --config "$RUN_DIR/config.yaml" \
    --dataset-root "$PROJECT_ROOT/data/active_matter" --protocol "$CHECK_ROOT/smoke_protocol.json" \
    --cache-root "$CHECK_ROOT/cache-1" --output-dir "$CHECK_ROOT/extraction-1" \
    --device cuda:0 --batch-size 4 --aggregation flatten \
    --smoke-limit 32 --smoke-sampling distributed --seed 42
)
```

Wait for successful completion, then submit CPU analysis:

```bash
(
  set -euo pipefail
  bash "$CONTROL" require-completed "$CHECK_ROOT/jobs/extract-29"
  bash "$CONTROL" require-completed "$CHECK_ROOT/jobs/extract-1"
  bash "$CONTROL" submit "$CHECK_ROOT/jobs/trajectory" -- \
    --export=ALL --partition=n2c48m24 --gres=none --mem=16G --cpus-per-task=4 \
    --time=00:15:00 --job-name=distributed-trajectory-smoke \
    --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
    "$REPO_ROOT/jobs/diagnose.sbatch" \
    --cache-index "$CHECK_ROOT/extraction-1/cache_index.json" "$CHECK_ROOT/extraction-29/cache_index.json" \
    --output-dir "$CHECK_ROOT/trajectory" --split valid --levels sample channel \
    --smoke-limit 32 --smoke-sampling distributed --seed 42 \
    --max-spectral-matrix-dim 128 --max-spectral-observations 32 \
    --statistics-batch-size 4 --plot-samples 32 --heatmap-features 16
)
```

Keep the reviewed source revision and dataset unchanged between extractions. Success requires identical selected original indices/IDs/order, targets, dimensions and sampling settings, separate checkpoint cache identities, numeric ordering 1 then 29, complete per-epoch manifests/figures and root `checkpoint_trajectory.csv`. Step-based checkpoint names are not used. Mismatched sampling/source/protocol is rejected, not silently normalized away.

## Stage 7 — Review accounting, outputs and preservation

Retrieve only recorded valid IDs. Failed submission records have no job_id and must not be used:

```bash
for record in "$CHECK_ROOT"/jobs/*; do
  if [[ -r "$record/job_id" ]]; then
    job_id=$(cat "$record/job_id")
    [[ "$job_id" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid job ID; inspect $record"; continue; }
    printf '\nRecord: %s; job: %s\n' "$record" "$job_id"
    sacct -j "$job_id" --format=JobID,State%30,ExitCode,Elapsed,ElapsedRaw,AllocTRES%70,ReqMem,MaxRSS
    bash "$CONTROL" require-completed "$record" || echo 'Not a successful completed stage; inspect logs/accounting'
  else
    printf 'No accepted job ID in %s; inspect submission.stderr/response\n' "$record"
  fi
done
(cd "$RUN_DIR"; sha256sum --check "$CHECK_ROOT/baseline-artifacts.sha256")
find "$CHECK_ROOT" -name evaluation_manifest.json -o -name diagnostic_manifest.json -o -name checkpoint_trajectory.csv
```

Also inspect `$CHECK_ROOT/probes/{linear_probe_metrics.csv,knn_metrics.csv,training_mean_metrics.csv,selection.json}`, cache-inspection JSON, diagnostic level metrics/eigenvalues/figures, root trajectory CSV and original source/config/checkpoint identity. Example logs use `$PROJECT_ROOT/logs/JOB_NAME_JOB_ID.out` and `.err`. Store the Slurm reports on scratch alongside the run root if needed; do not upload raw logs/caches/weights.

Parent MaxRSS may be blank while `.batch` step MaxRSS is present; blank is not zero usage. Use parent AllocTRES and actual allocated elapsed seconds for GPU-hours: GPU count × seconds / 3600, counting allocations/requeue attempts once and not double-counting typed/untyped GPU TRES or job steps. Diagnostic manifests' process-lifetime RSS/CUDA peaks complement, not replace, Slurm allocation accounting. Site GPU-memory/utilization fields vary; inspect available fields rather than inventing measurements.

A single 15-minute A100 request is 0.25 requested GPU-hours if fully used, not a measured forecast. Full evaluation/storage/wall-time estimates remain unavailable until smoke measurements exist. Estimate cache storage using measured N×D×4 bytes plus targets/metadata, and CPU diagnostic/kNN time separately; do not hold A100 allocations idle for CPU plots. Preserve course quota accounting (owner-reported 300 GPU-hours/student).

## Failure handling and scientific gate

- A failed submission never authorizes a dependent stage. If sbatch exited successfully but returned an invalid response, a job may exist: inspect the response/queue before retrying to avoid duplicate allocations. Choose fresh records only after resolving that ambiguity.
- Pending/failed upstream execution blocks dependent jobs. Accounting may lag; retry the completion gate after checking state.
- Incomplete outputs/cache directories after preemption are not overwritten. Requeue does not restore application state; retain complete compatible caches and use fresh paths after inspection.
- CPU requests must be n2c48m24/no GPU/16G. GPU examples explicitly use the A100 partition, one GPU and 32G. 32G is not a valid default for the approximately 24G CPU node.
- If selected labels remain constant, inspect diversity/source availability; do not interpret regression/PCA as meaningful scientific performance. Do not choose samples using features or probe scores.
- Do not change four-frame weights/configuration to force the brief's counts. The 16-frame arithmetic explanation is plausible, not instructor confirmation.
- Formal context/count/aggregation remains gated; never change smoke status to approved merely to bypass it. No SIGReg, unregularized JEPA, novel criterion or additional encoder training is authorized.
- Keep test locked until a separately approved final evaluation. These label-aware smoke subsets, scores and trajectories are functional checks only.
