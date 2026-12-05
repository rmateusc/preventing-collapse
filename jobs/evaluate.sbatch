#!/bin/bash
#SBATCH --job-name=frozen-evaluation
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --requeue

# Override resources/log destinations with sbatch options; never submits training.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/scratch/${USER:?USER is required}/dl_project}"
REPO_ROOT="${REPO_ROOT:-$PROJECT_ROOT/physical-representation-learning}"
export PROJECT_ROOT REPO_ROOT
runner="$REPO_ROOT/scripts/hpc/run_container.sh"
[[ -r "$runner" ]] || { echo "Missing runner: $runner" >&2; exit 1; }
runner_args=(bash "$runner")
while (($#)); do
    case "$1" in
        --cpu|--check-only) runner_args+=("$1"); shift ;;
        *) break ;;
    esac
done
exec "${runner_args[@]}" -- python -m frozen_eval.evaluate "$@"
