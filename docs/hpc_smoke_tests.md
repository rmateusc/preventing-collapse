# Owner-executed HPC validation command sheet

## Status

Prepared after implementation; **not executed**. The final combined Milestone 3 increment still needs manual review/commit before synchronization. The owner requested merging 3.2/3.3 into one commit, yielding eight implementation commits rather than nine. Do not submit anything merely because this sheet exists. Real data/GPU work needs owner authorization, and full scientific evaluation remains blocked on context/count and aggregation clarification.

Use Bash in the NYU OOD/Jupyter terminal, with VPN as required. No autonomous SSH, job submission, data download or GPU consumption is authorized. Keep test data locked throughout these development stages. All examples use existing dataset/environment/checkpoints.

## Stage 0 — Synchronize the reviewed branch and protect artifacts

On the local checkout, after manually committing the final increment:

```bash
git status --short --branch
git branch --show-current
git log --oneline main..HEAD
git diff --check
# Stop if status is dirty or the branch is not probes-diagnostics.
git push origin probes-diagnostics
git rev-parse HEAD
```

Record that full revision as EXPECTED_REV in the HPC shell. In the OOD terminal:

```bash
export PROJECT_ROOT="/scratch/$USER/dl_project"
export REPO_ROOT="$PROJECT_ROOT/physical-representation-learning"
export RUN_DIR="$PROJECT_ROOT/checkpoints/vicreg_full/active_matter-4frames-cnn-jepa-vicreg-full_2026-12-04_17-24-27"
export EXPECTED_REV='PASTE_REVIEWED_FULL_LOCAL_REVISION'
export CHECK_ROOT="$PROJECT_ROOT/evaluation/validation-$(date -u +%Y%m%dT%H%M%SZ)"
cd "$REPO_ROOT"
git status --short --branch
# Stop on unexpected edits; do not reset or discard them.
git fetch origin probes-diagnostics
if git show-ref --verify --quiet refs/heads/probes-diagnostics; then
  git switch probes-diagnostics
else
  git switch --track -c probes-diagnostics origin/probes-diagnostics
fi
git merge --ff-only origin/probes-diagnostics
test "$(git rev-parse HEAD)" = "$EXPECTED_REV"
git diff --exit-code bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db -- physics_jepa/
mkdir -p "$CHECK_ROOT" "$PROJECT_ROOT/logs"
test -r "$PROJECT_ROOT/env/dl_project.ext3"
test -r /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
test -d "$PROJECT_ROOT/data/active_matter/data/train"
test -d "$PROJECT_ROOT/data/active_matter/data/valid"
test -r "$RUN_DIR/config.yaml"
test -r "$RUN_DIR/ConvEncoder_1.pth"
test -r "$RUN_DIR/ConvEncoder_29.pth"
test -r "$RUN_DIR/ConvPredictor_29.pth"
sha256sum "$RUN_DIR/config.yaml" "$RUN_DIR/ConvEncoder_1.pth" \
  "$RUN_DIR/ConvEncoder_29.pth" "$RUN_DIR/ConvPredictor_29.pth" \
  > "$CHECK_ROOT/baseline-artifacts.sha256"
git rev-parse HEAD > "$CHECK_ROOT/source-revision.txt"
df -h "$PROJECT_ROOT"
```

These are interactive command templates; inspect each return status and stop at a failure. Do not replace missing files with fabricated artifacts. Use scratch quota tools in addition to `df`. Compare the preserved hashes again after all tests. The existing baseline runtime is owner-reported 9h35m22s for its successful allocation, not compute incurred by this implementation.

## Stage 1 — CPU imports, unit tests and split inspection

Use an authorized CPU allocation (`n2c48m24`) rather than holding an A100 idle. The generic runner does not allocate resources itself. Within that CPU allocation, run:

```bash
bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- python -c \
  'import torch, torchvision, numpy, h5py, hydra, omegaconf, timm, the_well, matplotlib; print(torch.__version__, torchvision.__version__, torch.version.cuda)'
bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- python -m unittest discover -s tests -q
bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- python -m frozen_eval.evaluate --help
bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- python -m frozen_eval.diagnose --help
bash -n jobs/evaluate.sbatch jobs/diagnose.sbatch jobs/experiment.sbatch scripts/hpc/run_container.sh
```

If imports fail, stop. Follow [environment protection/export instructions](hpc_environment.md); review any optional Matplotlib installation separately and record its resolved version. Do not mutate a live/read-only baseline overlay.

Inspect actual train/valid window construction and scalar order using the existing saved config, without a GPU or test data:

```bash
bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- \
  python - "$RUN_DIR/config.yaml" "$PROJECT_ROOT/data/active_matter" <<'PY'
import sys
from frozen_eval.encoder import load_config
from frozen_eval.data import EvaluationProtocol, build_dataset, assert_disjoint
cfg = load_config(sys.argv[1])
print('Saved architecture:', cfg['model'])
protocol = EvaluationProtocol(cfg['dataset']['num_frames'], cfg['dataset'].get('offset', 1),
                              cfg['dataset']['resolution'], 'flatten')
parts = [build_dataset(sys.argv[2], cfg, protocol, name, smoke_limit=32)
         for name in ('train', 'valid')]
assert_disjoint(*parts)
for part in parts:
    meta = part.cache_metadata()
    print(meta['split'], 'full windows:', meta['full_split_count'],
          'smoke windows:', len(part), 'label order:', meta['label_order'])
    print('Inventory:', meta['inventory'])
    print('First window:', meta['samples'][0], 'named targets:', part[0]['targets'])
PY
```

This hashes/inspects full requested splits and reads a few context/target windows; its I/O may be substantial. Verify scalar meanings against HDF5 names, official split files and dataset documentation, including distinct trajectory counts and lengths. The brief states 8,750/1,200/1,300 but four-frame construction is unresolved. Do not force counts or open test merely to settle development choices. Record any mismatch and obtain instructor/owner clarification before formal evaluation. A functional limit is not a scientific subset definition.

Export the actual environment and logs as documented in `hpc_environment.md`. Confirm output paths are writable and separate from checkpoints. Synthetic tests establish compatibility only, not physics findings.

## Stage 2 — Small real-data encoder extraction

Only after Stage 1 passes and a short GPU test is authorized, create a scratch smoke protocol. This explicitly selects flattening for functional checks only:

```bash
(set -o noclobber; cat > "$CHECK_ROOT/smoke_protocol.json" <<'JSON'
{
  "context_frames": 4,
  "stride": 1,
  "resolution": 224,
  "aggregation": "flatten",
  "status": "unresolved",
  "reference": "functional check only; scientific protocol unresolved",
  "expected_counts": null
}
JSON
)
```

Verify this matches the saved four-frame model. Submission (owner execution only):

```bash
sbatch --export=ALL --job-name=embedding-smoke --time=00:15:00 \
  --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
  "$REPO_ROOT/jobs/evaluate.sbatch" --mode extract \
  --checkpoint "$RUN_DIR/ConvEncoder_29.pth" --config "$RUN_DIR/config.yaml" \
  --dataset-root "$PROJECT_ROOT/data/active_matter" \
  --protocol "$CHECK_ROOT/smoke_protocol.json" --cache-root "$CHECK_ROOT/cache-final" \
  --output-dir "$CHECK_ROOT/extraction-final" --device cuda:0 --batch-size 4 --smoke-limit 32
```

Success: `extraction-final/evaluation_manifest.json` has `complete=true`, counts 32 (or explicitly fewer if the real split is smaller), noise 0, correct named labels, finite features and raw shape matching the reconstructed model; parameters/buffers remain unchanged. Inspect `cache_index.json` and per-cache manifests for checkpoint/config hashes and sample IDs. The anticipated shape from source is N×128×14×14; confirm it, do not assume it.

Record initialization, extraction throughput, Slurm runtime and peak GPU memory through authorized monitoring/accounting. Increase batch size to 8 or sample count only after observing memory/cost. The 15-minute request is a smoke limit, not an assertion it will finish; hashing may dominate. Do not keep idle GPU nodes open beyond useful work.

## Stage 3 — End-to-end probes on CPU caches

Reuse Stage 2 arrays without encoder/GPU work:

```bash
sbatch --export=ALL --partition=n2c48m24 --gres=none --job-name=probe-smoke \
  --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
  "$REPO_ROOT/jobs/evaluate.sbatch" --cpu --mode both \
  --cache-index "$CHECK_ROOT/extraction-final/cache_index.json" \
  --output-dir "$CHECK_ROOT/probes-final" --device cpu --smoke-limit 32 \
  --seed 42 --linear-epochs 3 --linear-warmup-epochs 0 --knn-neighbors 1 5
```

Success: selection is validation-only; train-derived normalization is recorded; both per-target/mean standardized MSEs are finite; `linear_probe_metrics.csv`, `knn_metrics.csv`, `training_mean_metrics.csv`, `selection.json` and the completion manifest exist. The scores are functional smoke values, not baseline findings. No test access is requested. Check chosen k against the actual training reference count.

## Stage 4 — CPU diagnostics and figures

```bash
sbatch --export=ALL --job-name=diagnostic-smoke \
  --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
  "$REPO_ROOT/jobs/diagnose.sbatch" \
  --cache-index "$CHECK_ROOT/extraction-final/cache_index.json" \
  --output-dir "$CHECK_ROOT/diagnostics-final" --split valid --smoke-limit 32 \
  --levels sample channel --seed 42 --max-spectral-matrix-dim 128 \
  --max-spectral-observations 32 --plot-samples 32 --heatmap-features 16 \
  --parameter-plots --pca-fit-samples 32
```

Success: `diagnostic_manifest.json`, metric/eigenvalue CSVs, level-specific figures and PCA metadata exist; all numbers are finite or deliberately null for undefined quantities; sample/channel axes and rank bounds are explicit; PCA is fitted on training only; zero eigenvalues do not break log plots. For 32 sample observations, attainable centered rank is at most 31 regardless of feature width. These data do not establish baseline collapse.

## Stage 5 — Two-checkpoint trajectory

A short GPU extraction/CPU analysis job template:

```bash
sbatch --export=ALL --partition=c12m85-a100-1 --gres=gpu:1 \
  --job-name=trajectory-smoke --time=00:15:00 \
  --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
  "$REPO_ROOT/jobs/diagnose.sbatch" --gpu \
  --checkpoint-dir "$RUN_DIR" --epochs 1 29 --config "$RUN_DIR/config.yaml" \
  --dataset-root "$PROJECT_ROOT/data/active_matter" --protocol "$CHECK_ROOT/smoke_protocol.json" \
  --cache-root "$CHECK_ROOT/cache-trajectory" --output-dir "$CHECK_ROOT/trajectory" \
  --device cuda:0 --batch-size 4 --smoke-limit 32 --levels sample channel \
  --max-spectral-matrix-dim 128 --max-spectral-observations 32 --plot-samples 32
```

This performs CPU plots after extraction in the same allocation; for efficiency, separate extraction jobs from cached CPU diagnosis once throughput is known. An alternative is to run Stage 2 for epoch 1 into distinct output/cache paths, then pass both cache indexes to the CPU diagnostic launcher. Never hold GPU time merely for long CPU analysis.

Success: epochs 1 and 29 are sorted correctly; step checkpoints are ignored; checkpoint hashes differ while data/target/order/config identities match; every epoch has isolated outputs; root `checkpoint_trajectory.csv` is complete. A second CPU cached run should open neither raw data nor encoder. Start with these two checkpoints, then consider 1/9/19/29, and only later all 15. Interpret trajectories scientifically only after protocol resolution and full sampling decisions.

## Monitoring, preservation and troubleshooting

After each authorized submission, record the returned job ID. Example monitoring commands:

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,State,Elapsed,AllocTRES,MaxRSS,ExitCode
tail -n 80 "$PROJECT_ROOT/logs/JOB_NAME_JOB_ID.out"
tail -n 80 "$PROJECT_ROOT/logs/JOB_NAME_JOB_ID.err"
sha256sum --check "$CHECK_ROOT/baseline-artifacts.sha256"
```

Slurm GPU-memory/utilization fields vary by site; inspect available accounting fields rather than inventing measurements. Successful process completion does not certify a scientific protocol. Preserve job IDs, source revisions, environment exports, manifest hashes and warnings.

- Missing import/image/activation: stop at CPU preflight; verify paths and review environment provisioning.
- Config/weight mismatch: use the saved run config and intended component checkpoint; never reinterpret 4-frame weights as a 16-frame architecture.
- Count/aggregation mismatch: keep formal mode blocked and obtain clarification; no arbitrary trim/pooling workaround.
- Cache mismatch: inspect identity differences; extract to a fresh cache root when needed. Never edit metadata to disguise incompatibility.
- Existing output/incomplete cache after preemption: inspect partial results, use fresh output paths, and retain complete compatible caches. Requeue does not restore application state.
- OOM/time limit: lower batch/spectral/plot limits for functional tests, record the change, and estimate full cost from actual measurements. Do not assume it is a learned collapse issue.
- Font warnings: set writable `MPLCONFIGDIR`/`XDG_CACHE_HOME` on scratch or use the temporary defaults; verify Matplotlib import/version and Agg output.

## Stage 6 — Full VICReg validation (blocked until approval)

Proceed only when all smoke checks pass and the fixed scientific window/context/aggregation protocol is confirmed. Create an approved protocol JSON with its reference and exact expected train/valid/test counts; do not merely switch the smoke status to approved. Remove smoke limits, use fresh evaluation/cache paths, fit full train-only normalization, select linear/kNN settings on validation, compute full/bounded diagnostics with recorded limits, and analyze selected epoch checkpoints consistently.

Test stays locked until the method/protocol is finalized and final evaluation is explicitly authorized. Diagnostic plots never use test. Final probe testing uses `--split test --allow-test`, writes validation selection before test access, and must not guide later tuning.

No full-run wall-time, memory or storage estimate is available yet. Derive feature storage from measured N×D×4 bytes per float32 cache plus metadata/targets, multiply by splits/checkpoints/representation variants actually retained, and verify scratch quota. Estimate GPU extraction time from measured initialization plus batches/throughput; estimate CPU kNN/diagnostic cost separately rather than charging it as GPU work. GPU hours are allocated GPU count × actual allocation seconds / 3600. A one-A100 15-minute request corresponds to at most 0.25 requested GPU-hours if fully used, not a measured forecast or permission to spend them. The owner-reported course quota is 300 GPU-hours per student. The agent has consumed no HPC GPU-hours.
