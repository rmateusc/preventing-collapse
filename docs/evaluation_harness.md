# Frozen evaluation harness and HPC launcher

## Status and boundaries

Owner-reported HPC validation and the distributed-sampling/resource follow-up are recorded in [the validation findings](hpc_validation_followup.md). The [new runbook](hpc_smoke_tests.md) uses fresh distributed caches and checked submission/completion gates.

`python -m frozen_eval.evaluate` unifies the existing shared extraction, validated caches, train-only normalization, linear probe and kNN implementations. It supports the original ConvEncoder checkpoints regardless of the training anti-collapse method, provided the saved architecture matches. No new objective, encoder update or historical training change is introduced.

Formal evaluation remains gated by the unresolved window/count and aggregation questions in [the protocol record](evaluation_protocol.md). This harness does not resolve those choices. Smoke outputs are explicitly nonformal. Actual data/GPU execution is for owner-authorized NYU Cloud Bursting jobs; all local integration tests use small synthetic fixtures.

## Modes and required inputs

```bash
python -m frozen_eval.evaluate --help
```

| Mode | Work |
|---|---|
| `--mode extract` | Extract/reuse train and validation caches; no probe fitting |
| `--mode linear` | Extract/reuse caches and select a single-layer probe on validation |
| `--mode knn` | Extract/reuse caches and select kNN settings on validation |
| `--mode both` | Both prescribed methods (default) |
| Any mode with `--cache-index` | Reuse previously exported, provenance-verified caches without raw data or encoder execution |

Live extraction requires `--checkpoint`, `--config`, `--dataset-root` (the existing `active_matter` directory), `--protocol` (explicit JSON), `--cache-root` and a fresh `--output-dir`. Prefer the resolved training `config.yaml` adjacent to the checkpoint, not a manually altered architecture. `--aggregation`, if supplied, must match the protocol. Probes require explicit flatten aggregation; raw maps are available for extraction/diagnostics only. No pooling is selected automatically.

Cache-only mode requires `--cache-index` and a fresh `--output-dir`. Do not mix it with dataset/protocol/cache-root extraction arguments. Optional paired `--checkpoint` and `--config` verify the current weight file/configuration against the recorded identity. Without these optional paths, it verifies the cached files and recorded identities, not current external weights or raw data. The cache index is trusted caller input; keep its lineage with the original extraction run. Editing an index to fit incompatible artifacts is not a valid cache migration.

The harness checks checkpoint/config/source identity, latent dimensions, split protocol/preprocessing, label order, noise policy, counts, formal/smoke status and detectable shard/trajectory overlap across consumed splits. Expected identities in the index are checked by `open_cache` against manifests, file hashes, shapes and dtypes. Live reuse reinspects current raw shards and constructs the expected identity anew. Source changes can invalidate live cache reuse; use the recorded index for explicitly documented historical cache analysis rather than silently claiming current extraction provenance.

## Functional smoke example (owner execution on HPC only)

Set paths to existing artifacts. This example does not download, submit or execute anything by itself. Create protocol JSON on scratch; flattening here is a **functional smoke choice only**, not approval of formal evaluation aggregation:

```bash
export PROJECT_ROOT="/scratch/$USER/dl_project"
export REPO_ROOT="$PROJECT_ROOT/physical-representation-learning"
export RUN_DIR="$PROJECT_ROOT/checkpoints/vicreg_full/active_matter-4frames-cnn-jepa-vicreg-full_2026-12-04_17-24-27"
mkdir -p "$PROJECT_ROOT/evaluation" "$PROJECT_ROOT/logs"
export SMOKE_ROOT
SMOKE_ROOT=$(mktemp -d "$PROJECT_ROOT/evaluation/distributed-example-XXXXXXXX")
# Use a new filename; noclobber protects an existing record.
(set -o noclobber; cat > "$SMOKE_ROOT/smoke_protocol.json" <<'JSON'
{
  "context_frames": 4,
  "stride": 1,
  "resolution": 224,
  "aggregation": "flatten",
  "status": "unresolved",
  "reference": "functional-smoke-only; formal protocol unresolved",
  "expected_counts": null
}
JSON
)
```

Inside the activated container or through the launcher:

```bash
python -m frozen_eval.evaluate \
    --mode both \
    --checkpoint "$RUN_DIR/ConvEncoder_29.pth" \
    --config "$RUN_DIR/config.yaml" \
    --dataset-root "$PROJECT_ROOT/data/active_matter" \
    --protocol "$SMOKE_ROOT/smoke_protocol.json" \
    --cache-root "$SMOKE_ROOT/cache" \
    --output-dir "$SMOKE_ROOT/first-run" \
    --aggregation flatten --smoke-limit 32 --smoke-sampling distributed --device cuda:0 --batch-size 4 \
    --seed 42 --linear-epochs 3 --linear-warmup-epochs 0 \
    --knn-neighbors 1 5 --knn-weights uniform
```

This selects deterministic trajectory-distributed windows with a smoke-only label-diversity safeguard and labels every result nonformal. Omission of the new strategy preserves leading-window extraction; explicit `--smoke-sampling leading` also remains supported. See [sampling provenance and legacy compatibility](smoke_sampling.md). It is not a baseline performance estimate. A split with fewer than k references causes an explicit error: reduce the requested k for that smoke test. Shard hashing scans the entire requested split even when only 32 windows are extracted; initialization overhead may dominate. No wall-time or throughput claim is made before measurements.

To separate GPU extraction from CPU probe fitting, run the same extraction inputs with `--mode extract`, then use the exported index:

```bash
python -m frozen_eval.evaluate --mode both \
    --cache-index "$SMOKE_ROOT/first-run/cache_index.json" \
    --output-dir "$SMOKE_ROOT/cpu-run" \
    --device cpu --smoke-limit 32 --smoke-sampling distributed --seed 42 \
    --linear-epochs 3 --linear-warmup-epochs 0 --knn-neighbors 1 5
```

The explicit smoke limit must match the cache. Formal caches require no smoke limit and an approved protocol with exact expected counts; count mismatch fails rather than trimming examples.

## Probe parameters

Linear defaults come from saved `ft` configuration. CLI overrides are `--linear-epochs`, `--linear-batch-size`, `--linear-lr`, `--linear-weight-decay`, `--linear-scheduler`, `--linear-warmup-epochs`, `--linear-min-lr` and `--seed`. A single supplied configuration is trained and its best epoch selected on validation. For multi-configuration linear search, use the existing programmatic `select_linear` interface; this CLI does not implicitly create a learning-rate grid.

kNN candidates are the Cartesian product of `--knn-neighbors` (default 1,5,10) and `--knn-weights` (default uniform). Euclidean distance is the only metric. `--knn-query-batch-size` and `--knn-reference-batch-size` bound temporary distance memory; kNN runs on CPU. `--device` controls live encoder extraction and the linear layer. Methods share training-only z-score normalization and primary standardized MSE definitions; [probe documentation](frozen_probes.md) details constants, ties and complexity.

## Validation and test separation

Default `--split valid` consumes train and validation only, even if the cache index also contains a test entry. There is no implicit test download, construction or cache open.

Final test evaluation requires **both** `--split test --allow-test`, a probe mode and a formal approved protocol; test smoke runs and extraction-only test runs are refused. It still fits/selects on train/valid first and atomically writes `selection.json` before accessing the test dataset/cache. The selected models/settings are then fixed for test predictions. Never use subsequent test performance for tuning, rerun design or checkpoint selection. Technical opt-in does not replace owner authorization or an approved scientific protocol.

For final test use, provide a cache index with a compatible test entry or live extraction paths for the approved protocol. No test results or test data were accessed during local development; test-gate integration tests use artificial, temporary fixtures only.

## Outputs and failure behavior

All outputs/cache arrays must be outside this repository, in new evaluation directories separate from checkpoint directories. Nothing overwrites existing weights or prior result directories. A completed run writes:

| File | Meaning |
|---|---|
| `evaluation_manifest.json` | Completion flag, checkpoint/config/source identity, software versions, protocol, actual/full counts, feature/raw shape, labels, selected settings, train-fitted normalization, metrics, runtime, device/job metadata and warnings |
| `cache_index.json` | Paths and full expected cache identities for only the consumed splits; scratch artifact, includes sample metadata |
| `selection.json` | Validation selections, normalization, seeds, selected epochs and candidate scores; written before test access; absent for extraction-only |
| `linear_probe_metrics.csv` | Per-target and arithmetic-mean standardized MSE for consumed query splits; supplementary original-scale MSE only per target |
| `knn_metrics.csv` | Same metric schema for selected kNN |
| `training_mean_metrics.csv` | Sanity reference, not an anti-collapse baseline |

Unused method CSVs are absent. No per-example predictions or raw embeddings are written into result reports. Raw arrays stay in cache directories. The cache index can be larger than the small metric reports because it carries ordered identity metadata; keep it on scratch with the caches. Review only small, appropriate derived results for future Git tracking.

JSON publication uses temporary-file replacement. An interrupted/failed run has no final `evaluation_manifest.json`; partial output directories and incomplete caches are deliberately not deleted or silently overwritten. On retry, choose a new output directory; complete compatible caches may be reused. Inspect an incomplete cache and choose a fresh cache root if necessary. A completion manifest certifies software completion, not scientific validity or approved interpretation. Runtime includes preparation/extraction/fitting, not Slurm queue time; job ID is recorded when present. GPU memory and full allocation accounting still require measured HPC logs.

## Evaluation SLURM launcher

`jobs/evaluate.sbatch` uses the existing read-only Singularity runner, logs its source/command through that runner, invokes only `python -m frozen_eval.evaluate`, and defaults to one A100/four CPUs/32 GB/15 minutes. Override resources and log paths with `sbatch` flags. Logs must have an existing parent directory before submission. The 15-minute default is a smoke request, not a measured full-run estimate.

Owner-executed submission template (append the extraction/probe arguments above):

```bash
bash "$REPO_ROOT/scripts/hpc/job_control.sh" submit "$SMOKE_ROOT/submission" -- \
    --export=ALL --time=00:15:00 \
    --output="$PROJECT_ROOT/logs/%x_%j.out" \
    --error="$PROJECT_ROOT/logs/%x_%j.err" \
    "$REPO_ROOT/jobs/evaluate.sbatch" \
    --mode both \
    --checkpoint "$RUN_DIR/ConvEncoder_29.pth" --config "$RUN_DIR/config.yaml" \
    --dataset-root "$PROJECT_ROOT/data/active_matter" \
    --protocol "$SMOKE_ROOT/smoke_protocol.json" \
    --cache-root "$SMOKE_ROOT/cache" \
    --output-dir "$SMOKE_ROOT/submitted-run" \
    --smoke-limit 32 --smoke-sampling distributed --device cuda:0 --batch-size 4 \
    --linear-epochs 3 --linear-warmup-epochs 0 --knn-neighbors 1 5
```

For cache-only CPU fitting, use `--partition=n2c48m24 --gres=none --mem=16G` before the script, and `--cpu` as its first script argument; also set harness `--device cpu`. Wrapper `--cpu` only disables container GPU passthrough. A leading wrapper `--check-only` validates paths/prints argv without executing the container. Scheduler help is not validation of the real container/environment.

The new evaluation launcher and the previously added generic `jobs/experiment.sbatch` now include the brief-required `#SBATCH --requeue`. This corrects the newly identified directive gap without editing the three historical scripts. Requeue does not restore training state or resume partial evaluation; existing-output guards may require manual recovery with fresh output/cache destinations after preemption. No jobs have been submitted by the agent.

## Local verification and remaining HPC work

Run:

```bash
python3 -m unittest discover -s tests -v
bash -n jobs/evaluate.sbatch jobs/experiment.sbatch scripts/hpc/run_container.sh
python3 -m frozen_eval.evaluate --help
```

Synthetic integration tests cover mock frozen encoder → named windows → extraction/cache → linear/kNN → JSON/CSV, deterministic cache-only reuse, extraction-only behavior, mismatched/corrupt identities, overwrite refusal, protocol/test gates, selection saved before artificial test access, and ignoring unused test index entries. Launcher tests check argv forwarding and absence of any training module invocation.

The owner reports successful real-data loading, saved encoder GPU extraction and 82 HPC tests at b80126a. Distributed membership/diversity, new resource defaults and the new workflow still require authorized HPC verification; CPU diagnostic job 58792 was pending when reported. Local missing dependencies were not installed. Resolve the formal protocol before any full evaluation, and measure initialization/throughput/storage/VRAM before estimating full costs. The [full staged HPC command sheet](hpc_smoke_tests.md) and [diagnostic harness](diagnostic_harness.md) are now available. No HPC validation has yet been performed by the agent.
