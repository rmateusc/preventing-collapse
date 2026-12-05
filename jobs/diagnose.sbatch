#!/bin/bash
#SBATCH --job-name=representation-diagnostics
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --requeue

# CPU cache analysis by default. GPU extraction needs sbatch resource overrides,
# leading --gpu here, AND --device cuda:0 for the Python harness.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/scratch/${USER:?USER is required}/dl_project}"
REPO_ROOT="${REPO_ROOT:-$PROJECT_ROOT/physical-representation-learning}"
export PROJECT_ROOT REPO_ROOT
runner="$REPO_ROOT/scripts/hpc/run_container.sh"
[[ -r "$runner" ]] || { echo "Missing runner: $runner" >&2; exit 1; }
runner_args=(bash "$runner")
gpu=false
while (($#)); do
    case "$1" in
        --gpu) gpu=true; shift ;;
        --cpu) gpu=false; shift ;;
        --check-only) runner_args+=(--check-only); shift ;;
        *) break ;;
    esac
done
$gpu || runner_args+=(--cpu)
exec "${runner_args[@]}" -- python -m frozen_eval.diagnose "$@"
