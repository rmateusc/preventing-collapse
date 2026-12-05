#!/usr/bin/env bash
# Thermal guard for ONE job on a machine that powers off hard when a CPU thermal zone gets too hot
# (the DGX Spark does at ~95 C). It freezes (SIGSTOP) the job when the hottest /sys/class/thermal
# zone gets hot and resumes it (SIGCONT) once it has cooled, so the job keeps its state and only
# loses wall time.
#
#   scripts/thermal_guard.sh [options] -- command [args...]   # start the command and guard it
#   scripts/thermal_guard.sh [options] --pid PID              # guard an already running process
#
#   --hot C           freeze at or above this temperature                       (default 90)
#   --cool C          resume at or below this temperature                       (default 86)
#   --kill C          kill the job when the temperature stays at or above this  (default 94)
#   --kill-samples N  ... for N consecutive samples, the job being frozen       (default 4 = 2 s)
#   --poll S          seconds between samples                                   (default 0.5)
#   --log FILE        also append the log lines to FILE
#
# What is signalled. Command mode: the command is started in its own session / process group
# (setsid) and every signal goes to that whole group and to the descendant tree, so children that
# were reparented or double-forked (data-loader workers, helper daemons that stay in the group)
# are covered, and nothing outside the job is ever touched. --pid mode: that process and its
# descendants.
#
# Sensor failures. The thermal zones that are readable at start-up are recorded. From then on a
# sample is valid only if EVERY one of them can be read as a number and the hottest is within
# 1..150 C. Anything else - a zone that disappeared or stopped answering (it might be the hottest
# one), garbage, no zones at all - is treated as UNSAFE: the job is frozen and stays frozen until a
# valid sample at or below --cool arrives.
#
# Kill. Reaching --hot freezes the job; the kill is the backstop for the case that it keeps heating
# anyway. It needs --kill-samples consecutive readings >= --kill (the job is frozen from the first
# of them), so one noisy sample does not destroy a long run. The default is 94 because the machine
# itself powers off at about 95.
#
# When the guard ends:
#   - job finished: the guard exits with the job's status (command mode).
#   - guard interrupted (Ctrl-C, TERM, HUP): command mode terminates the job it started (TERM, then
#     KILL after 10 s), because a heavy job must not run unguarded; --pid mode only resumes the
#     process (it is not ours) and says that it is now unguarded. Exit status 130.
#   - thermal kill: exit status 137.
#   - guard SIGKILLed (or the machine's OOM killer takes it): the guard can do nothing. The job is
#     left as it was: RUNNING UNGUARDED if it was running, or FROZEN FOREVER if it was frozen.
#     Recover by hand with the process group id printed at start-up:
#         kill -CONT -- -PGID     (resume)        kill -TERM -- -PGID; kill -CONT -- -PGID   (stop)
#     Jobs started through preventing_collapse.train also watch THERMAL_GUARD_PID (exported here)
#     and stop themselves within ~2 s when the guard disappears while they are running.
#
# Temperatures are integer deg C; sysfs reports milli-degrees.
# Test hook: THERMAL_GUARD_TEMP_FILE=<file or glob of files with milli-degree values> REPLACES the
# real sensors (/sys/class/thermal/thermal_zone*/temp). It is announced loudly at start-up; never
# set it for a real job.
set -u

HOT=90; COOL=86; KILL=94; KILL_SAMPLES=4; POLL=0.5; LOG=""; PID=""
while (( $# )); do
  case "$1" in
    --hot) HOT=$2; shift 2 ;;
    --cool) COOL=$2; shift 2 ;;
    --kill) KILL=$2; shift 2 ;;
    --kill-samples) KILL_SAMPLES=$2; shift 2 ;;
    --poll) POLL=$2; shift 2 ;;
    --log) LOG=$2; shift 2 ;;
    --pid) PID=$2; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,50p' "$0"; exit 0 ;;
    *) echo "thermal_guard: unknown option $1" >&2; exit 2 ;;
  esac
done
if (( COOL >= HOT || HOT >= KILL || KILL_SAMPLES < 1 )); then
  echo "thermal_guard: need cool < hot < kill and kill-samples >= 1" >&2; exit 2
fi

trap '' PIPE  # keep working if whatever reads our output (e.g. tee) goes away
say() { local line="[$(date +'%F %T')] thermal_guard: $*"; [[ -n $LOG ]] && echo "$line" >> "$LOG"; echo "$line" 2>/dev/null; return 0; }
ZONE_GLOB=${THERMAL_GUARD_TEMP_FILE:-/sys/class/thermal/thermal_zone*/temp}
read_zone() {  # sets v to the integer in file $1; fails if it cannot be read or is not a number
  v=""
  { read -r v < "$1"; } 2>/dev/null   # status ignored: a value without a trailing newline is still a value
  [[ $v =~ ^-?[0-9]+$ ]]
}
ZONES=()  # the zones readable at start-up; every later sample must cover all of them
for z in $ZONE_GLOB; do
  if read_zone "$z"; then ZONES+=("$z"); fi
done
sample() {  # sets t (hottest zone, milli-degrees C; empty if the sample is invalid) and bad_reason
  local z v max=""
  t=""; bad_reason=""
  if (( ${#ZONES[@]} == 0 )); then bad_reason="no readable thermal zone matched $ZONE_GLOB at start-up"; return; fi
  for z in "${ZONES[@]}"; do
    if ! read_zone "$z"; then bad_reason="zone $z unreadable (got '${v}')"; return; fi
    if [[ -z $max ]] || (( v > max )); then max=$v; fi
  done
  if (( max < 1000 || max > 150000 )); then bad_reason="implausible reading $max milli-C"; return; fi
  t=$max
}
tree() {  # $1 and all its descendants
  local p=$1 c
  echo "$p"
  for c in $(pgrep -P "$p" 2>/dev/null); do tree "$c"; done
}
signal_job() {  # the process group (command mode) and the descendant tree; twice, to catch forks in between
  local sig=$1 p
  for _ in 1 2; do
    [[ -n $GROUP ]] && kill "-$sig" -- "-$GROUP" 2>/dev/null
    for p in $(tree "$ROOT"); do kill "-$sig" "$p" 2>/dev/null; done
  done
}
job_alive() {  # the main process, or anything left in its group
  kill -0 "$ROOT" 2>/dev/null && return 0
  [[ -n $GROUP ]] && pgrep -g "$GROUP" >/dev/null 2>&1
}

CHILD=0; GROUP=""
if [[ -z $PID ]]; then
  (( $# )) || { echo "thermal_guard: give a command after -- or a --pid" >&2; exit 2; }
  export THERMAL_GUARD_PID=$$
  setsid "$@" &
  ROOT=$!; CHILD=1
  for _ in 1 2 3 4 5 6 7 8 9 10; do  # wait for setsid to take effect
    [[ $(ps -o pgid= -p "$ROOT" 2>/dev/null | tr -d ' ') == "$ROOT" ]] && { GROUP=$ROOT; break; }
    kill -0 "$ROOT" 2>/dev/null || break
    sleep 0.05
  done
else
  ROOT=$PID
  kill -0 "$ROOT" 2>/dev/null || { echo "thermal_guard: no such process $ROOT" >&2; exit 2; }
fi

frozen=0; n_freeze=0; frozen_ticks=0; ticks=0; peak=0; n_kill=0; killed=0; n_bad=0; bad_total=0
win_ticks=0; win_frozen=0; win_peak=0; t_start=$(date +%s); last_report=$t_start; last_bad_log=0
finish() {
  trap - EXIT INT TERM HUP
  signal_job CONT  # never leave the job frozen behind us
  local secs=$(( $(date +%s) - t_start )) pct=0
  (( ticks > 0 )) && pct=$(( 100 * frozen_ticks / ticks ))
  say "exit: guarded pid $ROOT for ${secs}s, froze it $n_freeze time(s), frozen ${pct}% of the samples, peak $((peak / 1000)) C, failed sensor reads $bad_total"
}
stop_job() {  # TERM, let it react, KILL what is left
  signal_job TERM; signal_job CONT
  for _ in $(seq 50); do job_alive || return 0; sleep 0.2; done
  signal_job KILL
}
interrupted() {
  if (( CHILD )); then
    say "signal received: stopping the job (it must not run unguarded)"
    stop_job
  else
    say "signal received: resuming pid $ROOT and leaving it running UNGUARDED"
  fi
  exit 130
}
trap 'finish' EXIT
trap 'interrupted' INT TERM HUP

if [[ -n ${THERMAL_GUARD_TEMP_FILE:-} ]]; then
  say "##############################################################################"
  say "## TEST MODE: temperatures are read from THERMAL_GUARD_TEMP_FILE=$THERMAL_GUARD_TEMP_FILE"
  say "## THE REAL SENSORS ARE IGNORED - THIS GUARD DOES NOT PROTECT THE MACHINE"
  say "##############################################################################"
fi
say "watching ${#ZONES[@]} thermal zone(s)"
say "guarding pid $ROOT${GROUP:+ (process group $GROUP)}: freeze >= $HOT C, resume <= $COOL C, kill >= $KILL C for $KILL_SAMPLES samples, poll ${POLL}s"
if (( CHILD )) && [[ -z $GROUP ]]; then
  say "WARNING: could not put the job in its own process group; only its descendant tree is signalled"
fi

while kill -0 "$ROOT" 2>/dev/null; do
  sample; tc="?"
  if [[ -z $t ]]; then
    # no trustworthy temperature: assume the worst
    n_bad=$((n_bad + 1)); bad_total=$((bad_total + 1)); n_kill=0
    now=$(date +%s)
    if (( !frozen )); then
      signal_job STOP; frozen=1; n_freeze=$((n_freeze + 1))
      say "SENSOR READ FAILED ($bad_reason): treating as UNSAFE, job frozen (#$n_freeze) until a valid reading <= $COOL C"
      last_bad_log=$now
    else
      signal_job STOP
      if (( now - last_bad_log >= 10 )); then
        say "SENSOR READ STILL FAILING ($n_bad in a row; $bad_reason): job stays frozen"
        last_bad_log=$now
      fi
    fi
  else
    (( n_bad > 0 )) && say "sensor readable again after $n_bad failed read(s): $((t / 1000)) C"
    n_bad=0; tc=$((t / 1000))
    (( t > peak )) && peak=$t
    (( t > win_peak )) && win_peak=$t
    if (( !frozen && t >= HOT * 1000 )); then
      signal_job STOP; frozen=1; n_freeze=$((n_freeze + 1))
      say "$((t / 1000)) C >= $HOT C: job frozen (#$n_freeze)"
    elif (( frozen && t <= COOL * 1000 )); then
      signal_job CONT; frozen=0
      say "$((t / 1000)) C <= $COOL C: job resumed"
    elif (( frozen )); then
      signal_job STOP  # keep it frozen even if something else sent SIGCONT
    fi
    if (( t >= KILL * 1000 )); then n_kill=$((n_kill + 1)); else n_kill=0; fi
    if (( n_kill >= KILL_SAMPLES )); then
      say "EMERGENCY: $((t / 1000)) C >= $KILL C for $n_kill samples with the job frozen: killing the job"
      signal_job TERM; signal_job CONT; sleep 2; signal_job KILL
      killed=1
      break
    fi
  fi
  ticks=$((ticks + 1)); win_ticks=$((win_ticks + 1))
  (( frozen )) && { frozen_ticks=$((frozen_ticks + 1)); win_frozen=$((win_frozen + 1)); }
  now=$(date +%s)
  if (( now - last_report >= 60 )); then
    say "now $tc C, peak $((win_peak / 1000)) C, job running $((100 - 100 * win_frozen / win_ticks))% of the last minute, freezes so far $n_freeze"
    last_report=$now; win_ticks=0; win_frozen=0; win_peak=0
  fi
  sleep "$POLL"
done

if (( killed )); then exit 137; fi
if (( CHILD )); then
  wait "$ROOT"; rc=$?
  if [[ -n $GROUP ]] && pgrep -g "$GROUP" >/dev/null 2>&1; then
    say "main process exited ($rc) but its process group still has members: $(pgrep -g "$GROUP" | tr '\n' ' '); stopping them"
    stop_job
  fi
  exit $rc
fi
exit 0
