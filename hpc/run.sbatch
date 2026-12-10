#!/bin/bash
#SBATCH --job-name=pc-job
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/preventing-collapse/logs/%x-%j.out
# Project brief: every job requeues itself when its spot instance is preempted. A requeued job runs this
# script again under the same job id; hpc/train.sh then continues from last.pt (but a job submitted with
# --fresh would start a new run directory again: use --fresh only for short tests). Append to the log so
# the requeued attempt does not overwrite the first one. The number of restarts is capped: after more than
# PC_MAX_RESTARTS (hpc/config.sh, default 3) restarts of this script, the job exits with an error.
#SBATCH --requeue
#SBATCH --open-mode=append
# Run any command inside the container as a batch job. Everything after the script name is the
# command; resources go on the sbatch line (they override the defaults above).
#
#   hpc/sbatch.sh --cpu --time=0:30:00 --job-name=pc-tests hpc/run.sbatch pytest tests
#   hpc/sbatch.sh --gpu --time=0:15:00 --job-name=pc-smoke hpc/run.sbatch python hpc/smoke_test.py
#
# CPU or GPU job is decided by hpc/sbatch.sh --cpu / --gpu (the partitions in hpc/config.sh).
# With PC_CONTINUE_AFTER=<job id> in the environment (hpc/submit_train.sh sets it), the command runs
# only if that job was stopped from outside (TIMEOUT, PREEMPTED, NODE_FAIL); after any other end
# (finished, failed, cancelled) there is nothing to continue and this job exits 0 at once. It also exits 0
# if that job is still running, pending or requeued after the wait: that job continues the run itself.
# With PC_NOTIFY_URL set (hpc/config.sh), it posts a notification when the command starts and when
# it ends (finished, failed, or stopped by Slurm), with the log's last lines.
set -euo pipefail
repo=${PC_REPO:-${SLURM_SUBMIT_DIR:-}}
[[ -f $repo/hpc/config.sh ]] || { echo "error: cannot find the repository; submit with hpc/sbatch.sh from the clone" >&2; exit 1; }
source "$repo/hpc/config.sh"
(( $# )) || { echo "usage: hpc/sbatch.sh --cpu|--gpu [sbatch options] hpc/run.sbatch COMMAND [ARGS...]" >&2; exit 2; }

printf -v cmd '%q ' "$@"
echo "[run] $(date -Is) on $(hostname), job ${SLURM_JOB_ID:-none}, ${SLURM_CPUS_PER_TASK:-?} CPUs, ${SLURM_MEM_PER_NODE:-?} MB"
echo "[run] commit $(git -C "$PC_REPO" rev-parse --short HEAD 2>/dev/null || echo '?')$(git -C "$PC_REPO" diff --quiet HEAD 2>/dev/null || echo ' (with uncommitted changes)')"
echo "[run] command: $cmd"

# `#SBATCH --requeue` has no limit of its own: stop a job that keeps being restarted (preempted again and
# again, or its instance shut down by the idle-GPU rule) instead of requeueing it forever.
# What is counted is how often THIS SCRIPT started for the job id, in $PC_LOGS/.starts/<job id>.
# SLURM_RESTART_COUNT cannot be used: on Cloud Bursting it also counts every failed attempt to bring up
# a spot node while the job is still waiting (15-44 seen on 2026-12-09 for jobs that had never run).
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    mkdir -p "$PC_LOGS/.starts"
    starts_file=$PC_LOGS/.starts/$SLURM_JOB_ID
    starts=$(( $(cat "$starts_file" 2>/dev/null || echo 0) + 1 ))
    echo "$starts" > "$starts_file"
    echo "[run] start $starts of job $SLURM_JOB_ID (Slurm restart count ${SLURM_RESTART_COUNT:-0}, which includes node start-up failures)"
    if (( starts > PC_MAX_RESTARTS + 1 )); then
        echo "[run] error: job $SLURM_JOB_ID has already started $(( starts - 1 )) times (limit: 1 + PC_MAX_RESTARTS=$PC_MAX_RESTARTS restarts): not running it again. Find out why it keeps stopping, then submit it again." >&2
        exit 1
    fi
fi

note=""
if [[ -n ${PC_CONTINUE_AFTER:-} ]]; then
    # The accounting database can lag the scheduler by a few seconds: wait out transitional states.
    for (( try = 0; ; try++ )); do
        prev=$(sacct -X -n -P -j "$PC_CONTINUE_AFTER" -o State 2>/dev/null | head -n 1 | awk '{print $1}' || true)
        case $prev in
            RUNNING|COMPLETING|PENDING|REQUEUED|RESIZING|SUSPENDED|STOPPED) ;;
            *) break ;;
        esac
        if (( try >= 6 )); then
            case $prev in
                RUNNING|PENDING|REQUEUED)
                    # Still alive (e.g. requeued after a preemption): it continues the run itself. Running
                    # here too would resume the same run twice, in parallel.
                    echo "[run] job $PC_CONTINUE_AFTER is still $prev: it continues its run itself, exiting"
                    exit 0 ;;
            esac
            prev=""; break
        fi
        sleep "${PC_SACCT_WAIT:-10}"
    done
    case $prev in
        TIMEOUT|PREEMPTED|NODE_FAIL)
            note="continues job $PC_CONTINUE_AFTER, which ended $prev"
            echo "[run] job $PC_CONTINUE_AFTER ended $prev: continuing it" ;;
        COMPLETED|FAILED|CANCELLED|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE)
            echo "[run] job $PC_CONTINUE_AFTER ended $prev: nothing to continue, exiting"
            exit 0 ;;
        *)
            note="continues job $PC_CONTINUE_AFTER (its end state is unknown)"
            echo "[run] state of job $PC_CONTINUE_AFTER unknown ('$prev' from sacct): continuing; hpc/train.sh decides" ;;
    esac
fi

# Push notifications (PC_NOTIFY_URL in hpc/config.sh): one now, one at the end.
job="${SLURM_JOB_NAME:-job} ${SLURM_JOB_ID:-?}"
log=$PC_LOGS/${SLURM_JOB_NAME:-}-${SLURM_JOB_ID:-}.out
pc_notify "$job started on $(hostname) ($USER)" "${note:+$note$'\n'}${cmd:0:300}" \
    || echo "[run] notification not sent (PC_NOTIFY_URL)" >&2
# Slurm ends a job (time limit, scancel, node shutdown) with SIGTERM to all its processes, SIGKILL
# 30 s later. Bash runs this trap once the command has ended, in time for the last notification.
stopped=""
trap 'stopped=1' TERM

nvidia-smi -L 2>/dev/null | grep '^GPU ' || echo "[run] no GPU in this job"
status=0
"$PC_REPO/hpc/container.sh" "$@" || status=$?
echo "[run] $(date -Is) exit status $status"

if [[ -n ${PC_NOTIFY_URL:-} ]]; then
    if [[ -n $stopped ]]; then outcome="stopped by Slurm (time limit, scancel or node shutdown)"
    elif (( status == 0 )); then outcome="finished"
    else outcome="FAILED (exit status $status)"
    fi
    # The log's last lines as a terminal shows them (a progress bar's last state), without [run] lines.
    last=$( { tail -c 20000 "$log" | sed 's/\r*$//; s/.*\r//' | grep -v -e '^[[:space:]]*$' -e '^\[run\]' | tail -n 4 \
              | cut -c1-200; } 2>/dev/null || true)
    pc_notify "$job $outcome after $(( SECONDS / 3600 )):$(printf '%02d' $(( SECONDS % 3600 / 60 ))) h" \
              "${last:+$last$'\n'}log: $log" || echo "[run] notification not sent (PC_NOTIFY_URL)" >&2
fi
exit "$status"
