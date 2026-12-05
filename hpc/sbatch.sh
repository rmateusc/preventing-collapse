#!/bin/bash
# Submit a Slurm job with this project's account, e-mail settings and log folder (login node).
#
#   hpc/sbatch.sh [sbatch options] SCRIPT [ARGS...]
#
#   hpc/sbatch.sh hpc/setup_env.sbatch
#   hpc/sbatch.sh --gres=gpu:1 --constraint=l40s --time=0:15:00 --job-name=pc-smoke hpc/run.sbatch python hpc/smoke_test.py
#   id=$(hpc/sbatch.sh --parsable hpc/setup_env.sbatch)      # job id only, for --dependency=afterok:$id
#
# Options given here come after the defaults below, so they win (e.g. --mail-type=NONE).
# The job inherits this shell's environment, including the paths set by hpc/config.sh.
# Log: $PC_LOGS/<job name>-<job id>.out (default /scratch/$USER/preventing-collapse/logs).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

if [[ ${1:-} == -h || ${1:-} == --help ]]; then sed -n '2,12p' "$0"; exit 0; fi
command -v sbatch >/dev/null || { echo "error: sbatch not found; run this on a Torch login node" >&2; exit 1; }
if [[ -z $PC_ACCOUNT ]]; then
    echo "error: no Slurm account. Set PC_ACCOUNT in hpc/config.sh or export SBATCH_ACCOUNT in ~/.bashrc" >&2
    echo "       (\`my_slurm_accounts\` lists yours; without one Slurm falls back to the invalid account 'users')." >&2
    exit 1
fi

# Slurm opens the log before the script starts; a missing folder kills the job with no log at all.
mkdir -p "$PC_LOGS"
opts=(--account="$PC_ACCOUNT" --output="$PC_LOGS/%x-%j.out")
[[ -n $PC_MAIL ]] && opts+=(--mail-type="$PC_MAIL_TYPE" --mail-user="$PC_MAIL")
exec sbatch "${opts[@]}" "$@"
