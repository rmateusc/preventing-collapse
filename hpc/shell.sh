#!/bin/bash
# Interactive shell inside the project container, on a new compute node.
#
#   hpc/shell.sh                      # interactive partition: 2 CPUs, 1 GB, 2 h (its nodes have 1.5 GB of RAM)
#   hpc/shell.sh --cpu                # CPU partition: 4 CPUs, 16 GB (e.g. to run Python on CPU)
#   hpc/shell.sh --gpu                # GPU partition: 4 CPUs, 16 GB, one GPU; leave as soon as you stop typing
#   hpc/shell.sh --cpu --time 1:00:00 --cpus 8 --mem 20G
#
# From an Open OnDemand terminal you are already inside a job: `hpc/container.sh COMMAND` runs a
# command in the container right there (e.g. `hpc/container.sh wandb login`), no new job needed.
#
# Run it from an Open OnDemand / Jupyter terminal (the shell lasts as long as that Jupyter session),
# or from a login node inside tmux (hpc/tmux.sh): an interactive job ends when its connection drops,
# so on a plain SSH shell this refuses to start (PC_NO_TMUX=1 overrides). On Cloud Bursting a GPU node
# whose GPU stays idle for 20 minutes is shut down, interactive or not.
# Inside, `hostname` and `nvidia-smi -L` confirm where you are; `exit` releases the node.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"

kind=interactive walltime=2:00:00 cpus="" mem=""
while (( $# )); do
    case "$1" in
        --gpu) kind=gpu; shift ;;
        --cpu) kind=cpu; shift ;;
        --time) walltime=$2; shift 2 ;;
        --cpus) cpus=$2; shift 2 ;;
        --mem) mem=$2; shift 2 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "error: unknown option $1" >&2; exit 2 ;;
    esac
done
if [[ -z ${TMUX:-} && -z ${SLURM_JOB_ID:-} && -z ${PC_NO_TMUX:-} ]]; then
    echo "error: a plain SSH shell, not inside tmux: the interactive job would die with the connection." >&2
    echo "       Run hpc/tmux.sh first, or use an Open OnDemand terminal (or PC_NO_TMUX=1 hpc/shell.sh ...)." >&2
    exit 1
fi
[[ -n $PC_ACCOUNT ]] || { echo "error: no Slurm account; set PC_ACCOUNT in hpc/config.sh" >&2; exit 1; }

part=()
case $kind in
    gpu) read -ra part <<<"$PC_SBATCH_GPU"; : "${cpus:=4}" "${mem:=16G}" ;;
    cpu) read -ra part <<<"$PC_SBATCH_CPU"; : "${cpus:=4}" "${mem:=16G}" ;;
    *)   read -ra part <<<"$PC_SBATCH_INTERACTIVE"; : "${cpus:=2}" "${mem:=1G}" ;;
esac
opts=(--account="$PC_ACCOUNT" ${part[@]+"${part[@]}"} --cpus-per-task="$cpus" --mem="$mem" --time="$walltime")
echo "requesting: ${opts[*]}"
# A new job, not a step of the Jupyter job this terminal may run in. If the allocation fails, srun
# returns here, on the node you started from: nothing below runs.
pc_leave_job_env
exec srun "${opts[@]}" --pty "$here/container.sh" bash --norc -i
