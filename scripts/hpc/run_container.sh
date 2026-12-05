#!/bin/bash
# Run an explicit argv in the existing HPC environment; never submits a job.
set -euo pipefail
usage() {
    echo 'Usage: bash scripts/hpc/run_container.sh [--cpu] [--check-only] -- COMMAND [ARG ...]'
    echo 'Environment: PROJECT_ROOT, REPO_ROOT, CONTAINER_IMAGE, CONTAINER_OVERLAY, THE_WELL_DATA_DIR'
}
cpu=false
check=false
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --cpu) cpu=true; shift ;;
        --check-only) check=true; shift ;;
        --) shift; break ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
(($#)) || { usage >&2; exit 2; }
export PROJECT_ROOT="${PROJECT_ROOT:-/scratch/${USER:?USER is required}/dl_project}"
export PROJECT="$PROJECT_ROOT"
export REPO_ROOT="${REPO_ROOT:-$PROJECT_ROOT/physical-representation-learning}"
export THE_WELL_DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_ROOT/data}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}"
CONTAINER_OVERLAY="${CONTAINER_OVERLAY:-$PROJECT_ROOT/env/dl_project.ext3}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
for path in "$REPO_ROOT" "$THE_WELL_DATA_DIR"; do
    [[ -d "$path" ]] || { echo "Missing directory: $path" >&2; exit 1; }
done
for path in "$CONTAINER_IMAGE" "$CONTAINER_OVERLAY"; do
    [[ -r "$path" ]] || { echo "Missing/unreadable file: $path" >&2; exit 1; }
done
command -v singularity >/dev/null || { echo 'singularity is required' >&2; exit 1; }
cd "$REPO_ROOT"
revision=$(git rev-parse HEAD)
echo "Source revision: $revision"
echo "Job: ${SLURM_JOB_ID:-interactive}; host: $(hostname); started: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "Project: $PROJECT_ROOT; data: $THE_WELL_DATA_DIR; W&B: $WANDB_MODE"
git status --short
printf 'Command:'; printf ' %q' "$@"; printf '\n'
args=(exec)
$cpu || args+=(--nv)
args+=(--bind "$PROJECT_ROOT:$PROJECT_ROOT" --bind "$REPO_ROOT:$REPO_ROOT" --bind "$THE_WELL_DATA_DIR:$THE_WELL_DATA_DIR")
args+=(--overlay "$CONTAINER_OVERLAY:ro" "$CONTAINER_IMAGE")
$check && { echo 'Check only: container and command were not executed.'; exit 0; }
# Positional arguments preserve spaces and literal shell characters without eval.
singularity "${args[@]}" /bin/bash -c '
    set -eo pipefail
    [[ -r /ext3/env.sh ]] || { echo "Missing /ext3/env.sh" >&2; exit 1; }
    source /ext3/env.sh
    cd "$REPO_ROOT"
    exec "$@"
' hpc-command "$@"
