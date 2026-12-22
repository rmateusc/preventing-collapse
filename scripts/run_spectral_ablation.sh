#!/bin/bash
# Owner-submitted job payload. Uses the existing runner and shared resume engine.
# Usage: ABLATION_ROOT=/absolute/stable/campaign bash scripts/run_spectral_ablation.sh CONDITION
set -euo pipefail
(($# == 1)) || { echo 'Expected channel-only, variance-only or spectral-only' >&2; exit 2; }
condition=$1
case "$condition" in
    channel-only) config=train_activematter_spectral_channel_only ;;
    variance-only) config=train_activematter_spectral_variance_only ;;
    spectral-only) config=train_activematter_spectral_spectral_only ;;
    *) echo "Unknown ablation: $condition" >&2; exit 2 ;;
esac
: "${ABLATION_ROOT:?Set a stable absolute campaign path, unchanged across requeues}"
[[ "$ABLATION_ROOT" == /* ]] || { echo 'ABLATION_ROOT must be absolute' >&2; exit 2; }
export PROJECT_ROOT="${PROJECT_ROOT:-/scratch/${USER:?USER is required}/dl_project}"
export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
runner="${ABLATION_RUNNER:-$PROJECT_ROOT/physical-representation-learning/scripts/hpc/run_container.sh}"
[[ -r "$runner" ]] || { echo "Missing existing runner: $runner" >&2; exit 1; }
export JEPA_OUT_PATH="$ABLATION_ROOT/checkpoints"
export JEPA_CACHE_PATH="${JEPA_CACHE_PATH:-$PROJECT_ROOT/dataset_cache}"
export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_ROOT/data}"
export WANDB_MODE=offline
export WANDB_NAME="multilevel-spectral-$condition"
export WANDB_RUN_GROUP="multilevel-spectral-$condition"
export WANDB_DIR="$ABLATION_ROOT/$condition"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
output="$JEPA_OUT_PATH/ablations/$condition"
mkdir -p "$WANDB_DIR" "$output"
# One writer per condition, but all three independent conditions may run together.
command -v flock >/dev/null || { echo 'flock is required on the HPC Linux host' >&2; exit 1; }
exec 9> "$WANDB_DIR/.run.lock"
flock -n 9 || { echo "A writer already holds $condition" >&2; exit 1; }
revision=$(git -C "$REPO_ROOT" rev-parse HEAD)
[[ -z "$(git -C "$REPO_ROOT" status --porcelain)" ]] || { echo 'Commit the reviewed code before HPC execution' >&2; exit 1; }
record="$WANDB_DIR/source-revision.txt"
if [[ -f "$record" ]]; then
    [[ "$(cat "$record")" == "$revision" ]] || { echo 'Source changed within this campaign; use the recorded checkout' >&2; exit 1; }
else
    printf '%s\n' "$revision" > "$record"
fi
args=(-m preventing_collapse.train "configs/$config.yaml")
checkpoint=$(find "$output" -mindepth 2 -maxdepth 2 -type f \( -name last.pt -o -name last.prev.pt \) -print -quit)
if [[ -n "$checkpoint" ]]; then
    # The team's resolver validates experiment config and handles previous-file fallback.
    args+=(--resume auto)
    echo "$condition: requesting compatible continuation from $output"
else
    weights=$(find "$output" -mindepth 2 -maxdepth 2 -type f -name '*.pth' -print -quit)
    [[ -z "$weights" ]] || { echo 'Weights exist without recovery state; inspect rather than restart silently' >&2; exit 1; }
    echo "$condition: no durable recovery checkpoint; initializing from scratch (first epoch may be repeated)"
fi
# Keep this parent alive to hold the advisory lock while the container runs.
bash "$runner" -- python "${args[@]}"
