#!/bin/bash
# Interactive shell inside the project container on a compute node (login node, inside tmux).
#
#   hpc/shell.sh                      # CPU: 4 cores, 16 GB, 2 h   (e.g. `wandb login`, `hf auth login`)
#   hpc/shell.sh --gpu l40s           # plus one GPU, for debugging; release it as soon as you stop typing
#   hpc/shell.sh --time 1:00:00 --cpus 8 --mem 32G
#
# An interactive job ends when its connection drops, so this refuses to start outside tmux (start
# one with hpc/tmux.sh; PC_NO_TMUX=1 overrides). Interactive jobs fall under the `interactive` QoS:
# at most 6 h, 16 CPUs, 60 GB. Inside, `hostname` and `nvidia-smi -L` confirm where you are.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"

gpu="" walltime=2:00:00 cpus=4 mem=16G
while (( $# )); do
    case "$1" in
        --gpu) gpu=$2; shift 2 ;;
        --time) walltime=$2; shift 2 ;;
        --cpus) cpus=$2; shift 2 ;;
        --mem) mem=$2; shift 2 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "error: unknown option $1" >&2; exit 2 ;;
    esac
done
if [[ -z ${TMUX:-} && -z ${PC_NO_TMUX:-} ]]; then
    echo "error: not inside tmux; the interactive job would die with the SSH connection." >&2
    echo "       Run hpc/tmux.sh first (or PC_NO_TMUX=1 hpc/shell.sh ...)." >&2
    exit 1
fi
[[ -n $PC_ACCOUNT ]] || { echo "error: no Slurm account; set PC_ACCOUNT in hpc/config.sh" >&2; exit 1; }

opts=(--account="$PC_ACCOUNT" --cpus-per-task="$cpus" --mem="$mem" --time="$walltime")
[[ -n $gpu ]] && opts+=(--gres=gpu:1 --constraint="$gpu")
echo "requesting: ${opts[*]}"
# If the allocation fails, srun returns here, on the login node: nothing below runs.
exec srun "${opts[@]}" --pty "$here/container.sh" bash --norc -i
