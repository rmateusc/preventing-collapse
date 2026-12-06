#!/bin/bash
# What your jobs are doing, in one read-only command (job e-mails do not arrive on Cloud Bursting).
# Run it where you submit from (an Open OnDemand terminal).
#
#   hpc/status.sh                # jobs of the last 2 days
#   hpc/status.sh --days 7
#   hpc/status.sh --no-gpu       # without the GPU utilization sample (saves ~10 s per GPU job)
#
# Shows: jobs waiting or running; every job of the last days and how it ended; for running jobs the
# last line of their log (the progress bar) and the GPU utilization right now; the last lines of jobs
# that did not end well; the newest checkpoints; the GPU and CPU hours you have used.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"

days=2 gpu=1
while (( $# )); do
    case "$1" in
        --days) days=$2; shift 2 ;;
        --no-gpu) gpu=0; shift ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "error: unknown option $1" >&2; exit 2 ;;
    esac
done
pc_leave_job_env     # srun below must reach the GPU job, not start a step of this terminal's job

section() { printf '\n== %s\n' "$*"; }
# FILE N: the log's last N non-empty lines as a terminal shows them (a progress bar's last state),
# colour codes removed.
last_lines() {
    if [[ ! -f $1 ]]; then echo "    (no log at $1)"; return; fi
    tail -c 30000 "$1" | sed 's/\r*$//; s/.*\r//' | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | grep -v '^[[:space:]]*$' \
        | tail -n "$2" | cut -c1-180 | sed 's/^/    /'
}
is_session() { [[ $1 == ood-* || $1 == sys/* ]]; }     # Open OnDemand's own jobs (Jupyter ...)

echo "$(date '+%Y-%m-%d %H:%M %Z') on $(hostname), user $USER, logs in $PC_LOGS"

section "waiting or running (PD = waiting, CF = node starting, R = running)"
squeue --me -o '%.9i %.16j %.15P %.2t %.10M %.10l %R' 2>&1

section "jobs of the last $days days, Open OnDemand sessions left out"
bad=()
rows=$(sacct -X -n -P -u "$USER" -S "now-${days}days" -o JobID,JobName,Partition,State,Start,Elapsed,ExitCode 2>&1) \
    || { echo "    sacct failed: $rows"; rows=""; }
printf '%-9s %-16s %-15s %-11s %-12s %-10s %-6s %s\n' JOBID NAME PARTITION STATE START ELAPSED EXIT ""
while IFS='|' read -r id name part state start elapsed code; do
    [[ -n $id ]] && ! is_session "$name" || continue
    state=${state%% *}                                   # "CANCELLED by 1234" -> CANCELLED
    case $state in
        COMPLETED) if [[ $code == 0:0 ]]; then note=ok; else note="exit $code"; bad+=("$id|$name"); fi ;;
        PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED) note="" ;;
        TIMEOUT) note="hit its time limit"; bad+=("$id|$name") ;;
        NODE_FAIL) note="node lost (shut down for an idle GPU?)"; bad+=("$id|$name") ;;
        OUT_OF_MEMORY) note="out of host memory: more --mem"; bad+=("$id|$name") ;;
        CANCELLED) note="cancelled" ;;
        *) note="see its log below"; bad+=("$id|$name") ;;
    esac
    [[ $start == 20* ]] && start=${start:5:11} && start=${start/T/ }
    printf '%-9s %-16s %-15s %-11s %-12s %-10s %-6s %s\n' "$id" "${name:0:16}" "${part:0:15}" "$state" \
        "$start" "$elapsed" "$code" "$note"
done <<<"$rows"

running=()
while IFS='|' read -r id name tres; do
    [[ -n $id ]] && ! is_session "$name" && running+=("$id|$name|$tres")
done < <(squeue --me -h -t RUNNING -o '%i|%j|%b' 2>/dev/null)
if (( ${#running[@]} )); then
    section "running jobs: last line of the log$( (( gpu )) && echo ', GPU utilization now (5 samples, 1 s apart)')"
    for entry in "${running[@]}"; do
        IFS='|' read -r id name tres <<<"$entry"
        echo "$id $name"
        last_lines "$PC_LOGS/$name-$id.out" 1
        if (( gpu )) && [[ $tres == *gpu* ]]; then
            sample=$(timeout 40 srun --jobid="$id" --overlap --ntasks=1 bash -c \
                'for i in 1 2 3 4 5; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits; sleep 1; done' 2>&1)
            if grep -q '^[0-9]' <<<"$sample"; then
                awk -F', *' '/^[0-9]/ {u = u $1 "% "; m = $2} END {printf "    GPU: %s  memory %.1f GB\n", u, m / 1024}' <<<"$sample"
            else
                echo "    GPU: could not sample ($(head -n 1 <<<"$sample" | cut -c1-120))"
            fi
        fi
    done
fi

if (( ${#bad[@]} )); then
    section "last lines of the jobs that did not end well (the 3 newest)"
    for entry in "${bad[@]:$(( ${#bad[@]} > 3 ? ${#bad[@]} - 3 : 0 ))}"; do
        IFS='|' read -r id name <<<"$entry"
        echo "$id $name: $PC_LOGS/$name-$id.out"
        last_lines "$PC_LOGS/$name-$id.out" 4
    done
fi

section "newest checkpoints (last.pt is rewritten every 100 steps) in $JEPA_OUT_PATH"
ckpts=$(find "$JEPA_OUT_PATH" -mindepth 2 -maxdepth 2 -name last.pt -printf '%T@ %h\n' 2>/dev/null | sort -rn | head -n 5)
if [[ -n $ckpts ]]; then
    awk -v now="$(date +%s)" '{ age = (now - $1) / 60; n = split(substr($0, index($0, " ") + 1), p, "/")
        printf "    %-14s %s\n", (age < 120 ? int(age) " min ago" : int(age / 60) " h ago"), p[n] }' <<<"$ckpts"
else
    echo "    (none yet)"
fi

section "your use of $PC_ACCOUNT (as Slurm counts it, against your limit)"
row=$(sshare -n -P -A "$PC_ACCOUNT" -u "$USER" -o User,GrpTRESMins,GrpTRESRaw 2>/dev/null \
      | awk -F'|' -v u="$USER" '{gsub(/ /, "", $1)} $1 == u' | head -n 1)
tres() { tr ',' '\n' <<<"$1" | sed -n "s|^$2=||p" | head -n 1; }     # LIST KEY -> value
if [[ -n $row ]]; then
    IFS='|' read -r _ limits used <<<"$row"
    for kind in gres/gpu:GPU cpu:CPU; do
        key=${kind%%:*} label=${kind#*:}
        awk -v u="$(tres "$used" "$key")" -v l="$(tres "$limits" "$key")" -v k="$label" 'BEGIN {
            if (u == "") { printf "    %s hours: unknown\n", k; exit }
            if (l == "") printf "    %s hours: %.1f used (no limit)\n", k, u / 60
            else printf "    %s hours: %.1f used of %.0f, %.1f left\n", k, u / 60, l / 60, (l - u) / 60 }'
    done
else
    echo "    unknown (sshare gave nothing for $USER in $PC_ACCOUNT)"
fi
