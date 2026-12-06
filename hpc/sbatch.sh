#!/bin/bash
# Submit a Slurm job with this project's account, e-mail settings and log folder.
#
#   hpc/sbatch.sh [--cpu | --gpu] [sbatch options] SCRIPT [ARGS...]
#
#   hpc/sbatch.sh --cpu --time=0:30:00 --job-name=pc-tests hpc/run.sbatch pytest tests
#   hpc/sbatch.sh --gpu --time=0:15:00 --job-name=pc-smoke hpc/run.sbatch python hpc/smoke_test.py
#   id=$(hpc/sbatch.sh --cpu --parsable hpc/setup_env.sbatch)    # job id only, for --dependency=afterok:$id
#
# --cpu / --gpu (must come first) add the partition options of hpc/config.sh (PC_SBATCH_CPU /
# PC_SBATCH_GPU). Options given here come after the defaults, so they win (e.g. --mail-type=NONE).
# The job gets this shell's environment, including hpc/config.sh's paths, but not the variables of
# the Slurm job this shell may itself run in (an Open OnDemand / Jupyter terminal is one).
# Log: $PC_LOGS/<job name>-<job id>.out (default /scratch/$USER/preventing-collapse/logs).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

if [[ ${1:-} == -h || ${1:-} == --help ]]; then sed -n '2,14p' "$0"; exit 0; fi
kind=()
case ${1:-} in
    --cpu) read -ra kind <<<"$PC_SBATCH_CPU"; shift ;;
    --gpu) read -ra kind <<<"$PC_SBATCH_GPU"; shift ;;
esac
command -v sbatch >/dev/null || { echo "error: sbatch not found; run this where you submit jobs from" >&2; exit 1; }
if [[ -z $PC_ACCOUNT ]]; then
    echo "error: no Slurm account. Set PC_ACCOUNT in hpc/config.sh or export SBATCH_ACCOUNT in ~/.bashrc" >&2
    echo "       (without one Slurm falls back to the invalid account 'users')." >&2
    exit 1
fi

# Slurm opens the log before the script starts; a missing folder kills the job with no log at all.
mkdir -p "$PC_LOGS"
opts=(--account="$PC_ACCOUNT" --output="$PC_LOGS/%x-%j.out" --export=ALL)
[[ -n $PC_MAIL ]] && opts+=(--mail-type="$PC_MAIL_TYPE" --mail-user="$PC_MAIL")
pc_leave_job_env
exec sbatch "${opts[@]}" ${kind[@]+"${kind[@]}"} "$@"
