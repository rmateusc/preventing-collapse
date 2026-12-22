#!/bin/bash
# Owner-executed only. Reuses the existing submission-record helper/container runner.
set -euo pipefail
if [[ $# -lt 3 ]]; then
    echo 'Usage: bash scripts/hpc/submit_capacity.sh CRITERION feasibility ABS_RECORD_DIR' >&2
    echo '       bash scripts/hpc/submit_capacity.sh CRITERION full ABS_RECORD_DIR FEASIBILITY_REPORT MAX_HOURS' >&2
    echo 'Set CAPACITY_VARIANCE=5.0 only for a separately controlled spectral condition.' >&2
    exit 2
fi
criterion=$1 mode=$2 record=$3
export PROJECT_ROOT="${PROJECT_ROOT:-/scratch/$USER/dl_project}"
export REPO_ROOT="${REPO_ROOT:-$PROJECT_ROOT/preventing-collapse}"
if [[ -n "${SUPPLEMENTAL_PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$SUPPLEMENTAL_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
fi
export CAPACITY_VARIANCE="${CAPACITY_VARIANCE:-1.0}"
helper="$PROJECT_ROOT/physical-representation-learning/scripts/hpc/job_control.sh"
runner="$PROJECT_ROOT/physical-representation-learning/scripts/hpc/run_container.sh"
case "$criterion" in vicreg|sigreg|unregularized|spectral) ;; *) echo 'Unknown criterion' >&2; exit 2 ;; esac
[[ "$record" == /* && "$record" != *','* && "$record" != *$'\n'* ]] || { echo 'Use an absolute record path without commas/newlines' >&2; exit 2; }
[[ ! -e "$record" ]] || { echo 'Submission directory already exists; choose a fresh path' >&2; exit 2; }
case "$mode" in
    feasibility)
        [[ $# == 3 ]] || exit 2
        limit=00:30:00
        ;;
    full)
        [[ $# == 5 ]] || exit 2
        bash "$helper" require-completed "$(dirname "$4")/submission"
        # The existing runner prints provenance before command output; only the final line is hours.
        hours=$(bash "$runner" --cpu -- python -m preventing_collapse.capacity_plan \
            --config "configs/train_activematter_large_${criterion}.yaml" \
            --report "$4" --max-hours "$5" --variance "$CAPACITY_VARIANCE" | tail -n 1)
        [[ "$hours" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid feasibility allocation result' >&2; exit 1; }
        limit="${hours}:00:00"
        ;;
    *) echo 'Use feasibility or full' >&2; exit 2 ;;
esac
export EXPERIMENT_DIR="$record" CAPACITY_CRITERION="$criterion" CAPACITY_MODE="$mode"
bash "$helper" submit "$record/submission" -- \
    --time="$limit" --job-name="capacity-$criterion-$mode" \
    --output="$record/slurm-%j.out" --error="$record/slurm-%j.err" \
    "$REPO_ROOT/scripts/hpc/capacity.sbatch"
