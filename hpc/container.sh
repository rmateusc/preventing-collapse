#!/bin/bash
# Run one command inside the project container, from the repository root (compute nodes only).
#
#   hpc/container.sh COMMAND [ARGS...]
#
# Used by hpc/run.sbatch (batch jobs) and hpc/shell.sh (interactive jobs); you rarely call it
# directly. The environment overlay is mounted read-only, so any number of jobs can use it at once.
# The GPU is passed in (--nv) only when this job really has one: CPU jobs sometimes land on GPU
# nodes, where nvidia-smi exists but lists no device.
# Inside, /ext3/env.sh puts the venv first on PATH and hpc/config.sh sets the data / output / cache
# paths, so `python -m preventing_collapse.train ...` works as on the workstation.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

(( $# )) || { sed -n '2,11p' "$0" >&2; exit 2; }
if [[ -z ${SLURM_JOB_ID:-} && -z ${PC_ALLOW_LOGIN_NODE:-} ]]; then
    echo "error: not inside a Slurm job. Login nodes are for editing, git and sbatch only:" >&2
    echo "       submit with hpc/sbatch.sh --cpu|--gpu ... hpc/run.sbatch COMMAND, or open hpc/shell.sh." >&2
    exit 1
fi
if [[ ! -f $PC_OVERLAY || ! -f $PC_ENV/sif_path ]]; then
    echo "error: no environment in $PC_ENV; build it first: hpc/submit_setup.sh" >&2
    exit 1
fi
sif=$(<"$PC_ENV/sif_path")

nv=()
if nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then nv=(--nv); fi

# $HOME is visible by default; the clone only needs a bind if it lives elsewhere.
binds=(--bind "$PC_SCRATCH")
[[ -d /scratch/$USER && $PC_SCRATCH != /scratch/$USER/* ]] && binds+=(--bind "/scratch/$USER")
[[ $PC_REPO == "$HOME"/* ]] || binds+=(--bind "$PC_REPO")
[[ -n $PC_BIND ]] && binds+=(--bind "$PC_BIND")

# Libraries otherwise see every core of the node and oversubscribe the ones we were given.
n=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n

# The host environment (including the variables exported by hpc/config.sh) passes into the container.
exec "$PC_APPTAINER" exec ${nv[@]+"${nv[@]}"} --overlay "$PC_OVERLAY:ro" "${binds[@]}" "$sif" \
    bash -c 'source /ext3/env.sh && source "$PC_REPO/hpc/config.sh" && cd "$PC_REPO" && exec "$@"' bash "$@"
