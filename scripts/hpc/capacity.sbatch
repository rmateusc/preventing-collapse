#!/bin/bash
#SBATCH --job-name=jepa-capacity
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --requeue
# Time and log paths are supplied by submit_capacity.sh after feasibility review.
set -euo pipefail
: "${EXPERIMENT_DIR:?Set a stable, independent experiment directory}"
: "${CAPACITY_CRITERION:?Use vicreg, sigreg, unregularized, or spectral}"
: "${CAPACITY_MODE:?Use feasibility or full}"
export PROJECT_ROOT="${PROJECT_ROOT:-/scratch/$USER/dl_project}"
export REPO_ROOT="${REPO_ROOT:-$PROJECT_ROOT/preventing-collapse}"
export WANDB_MODE=offline WANDB_ENTITY=preventing-collapse WANDB_PROJECT=experiment
export WANDB_DIR="$EXPERIMENT_DIR/wandb"
if [[ -n "${SUPPLEMENTAL_PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$SUPPLEMENTAL_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
fi
unset WANDB_NAME WANDB_RUN_GROUP
runner="$PROJECT_ROOT/physical-representation-learning/scripts/hpc/run_container.sh"
case "$CAPACITY_CRITERION" in vicreg|sigreg|unregularized|spectral) ;; *) exit 2 ;; esac
config="configs/train_activematter_large_${CAPACITY_CRITERION}.yaml"
command=(python -m preventing_collapse.capacity "$config" "out_path=$EXPERIMENT_DIR/outputs")
if [[ "$CAPACITY_CRITERION" == spectral ]]; then
    case "${CAPACITY_VARIANCE:-1.0}" in 1|1.0|5|5.0) ;; *) exit 2 ;; esac
    command+=("train.spectral.variance_coeff=${CAPACITY_VARIANCE:-1.0}")
fi
case "$CAPACITY_MODE" in
    feasibility) command+=(--feasibility --train-batches 34 --val-batches 2 --report "$EXPERIMENT_DIR/feasibility.json") ;;
    full) command+=(--recover) ;;
    *) exit 2 ;;
esac
mkdir -p "$WANDB_DIR"
cd "$REPO_ROOT"
exec bash "$runner" -- "${command[@]}"
