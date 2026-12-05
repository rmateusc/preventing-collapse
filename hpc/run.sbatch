#!/bin/bash
#SBATCH --job-name=pc-job
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/preventing-collapse/logs/%x-%j.out
# Run any command inside the container as a batch job. Everything after the script name is the
# command; resources go on the sbatch line (they override the defaults above).
#
#   hpc/sbatch.sh --cpus-per-task=4 --mem=16G --time=8:00:00 --job-name=pc-download hpc/run.sbatch hpc/download_data.sh
#   hpc/sbatch.sh --gres=gpu:1 --constraint=l40s --time=0:15:00 --job-name=pc-smoke hpc/run.sbatch python hpc/smoke_test.py
#
# CPU or GPU job is decided by what you ask for: a GPU job needs --gres=gpu:1 and --constraint=<type>.
# With PC_CONTINUE_AFTER=<job id> in the environment (hpc/submit_train.sh sets it), the command runs
# only if that job was stopped from outside (TIMEOUT, PREEMPTED, NODE_FAIL); after any other end
# (finished, failed, cancelled) there is nothing to continue and this job exits 0 at once.
set -euo pipefail
repo=${PC_REPO:-${SLURM_SUBMIT_DIR:-}}
[[ -f $repo/hpc/config.sh ]] || { echo "error: cannot find the repository; submit with hpc/sbatch.sh from the clone" >&2; exit 1; }
source "$repo/hpc/config.sh"
(( $# )) || { echo "usage: hpc/sbatch.sh [sbatch options] hpc/run.sbatch COMMAND [ARGS...]" >&2; exit 2; }

printf -v cmd '%q ' "$@"
echo "[run] $(date -Is) on $(hostname), job ${SLURM_JOB_ID:-none}, ${SLURM_CPUS_PER_TASK:-?} CPUs, ${SLURM_MEM_PER_NODE:-?} MB"
echo "[run] commit $(git -C "$PC_REPO" rev-parse --short HEAD 2>/dev/null || echo '?')$(git -C "$PC_REPO" diff --quiet HEAD 2>/dev/null || echo ' (with uncommitted changes)')"
echo "[run] command: $cmd"

if [[ -n ${PC_CONTINUE_AFTER:-} ]]; then
    # The accounting database can lag the scheduler by a few seconds: wait out transitional states.
    for (( try = 0; ; try++ )); do
        prev=$(sacct -X -n -P -j "$PC_CONTINUE_AFTER" -o State 2>/dev/null | head -n 1 | awk '{print $1}' || true)
        case $prev in
            RUNNING|COMPLETING|PENDING|REQUEUED|RESIZING|SUSPENDED|STOPPED) ;;
            *) break ;;
        esac
        (( try < 6 )) || { prev=""; break; }
        sleep "${PC_SACCT_WAIT:-10}"
    done
    case $prev in
        TIMEOUT|PREEMPTED|NODE_FAIL)
            echo "[run] job $PC_CONTINUE_AFTER ended $prev: continuing it" ;;
        COMPLETED|FAILED|CANCELLED|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE)
            echo "[run] job $PC_CONTINUE_AFTER ended $prev: nothing to continue, exiting"
            exit 0 ;;
        *)
            echo "[run] state of job $PC_CONTINUE_AFTER unknown ('$prev' from sacct): continuing; hpc/train.sh decides" ;;
    esac
fi

nvidia-smi -L 2>/dev/null | grep '^GPU ' || echo "[run] no GPU in this job"
status=0
"$PC_REPO/hpc/container.sh" "$@" || status=$?
echo "[run] $(date -Is) exit status $status"
exit "$status"
