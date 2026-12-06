#!/bin/bash
# Build the environment and check it: the first thing to run with a new cluster account.
#
#   hpc/submit_setup.sh [--download] [--no-smoke] [--rebuild]
#
# Submits, as separate jobs:
#   1. hpc/setup_env.sbatch on a CPU node (~2 min on Cloud Bursting): the Python environment in an overlay
#   2. once 1 has succeeded: hpc/smoke_test.py on one GPU (a few minutes; --no-smoke leaves it out)
#   3. with --download, once 1 has succeeded: the active_matter dataset (49 GB, ~10 min) on a CPU node
# and prints the job ids and log files. After a failure, run it again: finished build steps are skipped.
# --rebuild starts the environment from an empty overlay.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"

download=0 smoke=1 setup_args=()
while (( $# )); do
    case "$1" in
        --download) download=1; shift ;;
        --no-smoke) smoke=0; shift ;;
        --rebuild) setup_args=(--rebuild); shift ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "error: unknown option $1" >&2; exit 2 ;;
    esac
done

submit() { local id; id=$("$here/sbatch.sh" "$@"); echo "${id%%;*}"; }

setup=$(submit --cpu --parsable "$here/setup_env.sbatch" ${setup_args[@]+"${setup_args[@]}"})
echo "submitted pc-setup     $setup   (CPU)   log: $PC_LOGS/pc-setup-$setup.out"
if (( smoke )); then
    id=$(submit --gpu --parsable --dependency="afterok:$setup" --cpus-per-task=4 --mem=16G --time=0:20:00 \
         --job-name=pc-smoke "$here/run.sbatch" python hpc/smoke_test.py --compile)
    echo "submitted pc-smoke     $id   (GPU, after $setup)   log: $PC_LOGS/pc-smoke-$id.out"
fi
if (( download )); then
    id=$(submit --cpu --parsable --dependency="afterok:$setup" --cpus-per-task=4 --mem=8G --time=8:00:00 \
         --job-name=pc-download "$here/run.sbatch" hpc/download_data.sh)
    echo "submitted pc-download  $id   (CPU, after $setup)   log: $PC_LOGS/pc-download-$id.out"
fi
echo
echo "watch:  squeue --me                (PD = waiting, CF = cloud node starting, R = running)"
echo "        tail -f $PC_LOGS/pc-setup-$setup.out"
