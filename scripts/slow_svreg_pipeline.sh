#!/usr/bin/env bash
# Slow SVReg, unattended, on this machine: one job at a time, each under the thermal guard of
# scripts/launch_train.sh / launch_probe.sh (start-up checks, tmux, logs as usual).
#
#   1. smoke   1 epoch, lambda 10, 32 clips per micro-batch: memory and a finite loss
#              (out of memory -> the same smoke at 16 clips, and 16 for everything after)
#   2. screen  lambda 10 and lambda 100, 6 epochs each, seed 0; each probed in development mode
#   3. final   the better lambda ((ridge + kNN) / 2 on the validation half; tie -> smaller), 30 epochs,
#              probed in development mode
#   4. reference  the two-scale seed0 encoder (epoch 29) through the same development-mode probe
#   5. summary    logs/slow-svreg/summary.md (with Rafael's 6-epoch runs from wandb)
# Every probe is development mode: validation only. The pipeline never passes --final, never runs
# score.py, and never reads the test split.
#
#   scripts/slow_svreg_pipeline.sh               start in the detached tmux session 'slow-svreg', return
#   scripts/slow_svreg_pipeline.sh status        where it is
#   scripts/slow_svreg_pipeline.sh --dry-run     print the plan, start nothing
#   scripts/slow_svreg_pipeline.sh --foreground  run in this terminal (what the tmux session runs)
#
# After a crash, a guard kill or a shutdown: run the same command again. Finished stages are skipped
# (state in logs/slow-svreg/state), an interrupted training continues from its last.pt.
# Stop: tmux kill-session -t slow-svreg, then tmux send-keys -t ss-train C-c (or ss-probe) for a running job.
#
# Settings (environment): PERF=gb10_fast BATCH=32 RUN_PREFIX=gb3050 LAMBDAS="10 100" SCREEN_EPOCHS=6
#   FINAL_EPOCHS=30 REFERENCE_CKPT=<two-scale ConvEncoder_29.pth, '' to skip>
#   For tests: LAUNCH_TRAIN, LAUNCH_PROBE (launcher scripts), SESSION_PREFIX, POLL (s), STATE_DIR.
set -uo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
PERF=${PERF:-gb10_fast}
BATCH=${BATCH:-32}
RUN_PREFIX=${RUN_PREFIX:-gb3050}
LAMBDAS=${LAMBDAS:-10 100}
SCREEN_EPOCHS=${SCREEN_EPOCHS:-6}
FINAL_EPOCHS=${FINAL_EPOCHS:-30}
CONFIG=configs/train_activematter_slow_svreg.yaml
LAUNCH_TRAIN=${LAUNCH_TRAIN:-$repo/scripts/launch_train.sh}
LAUNCH_PROBE=${LAUNCH_PROBE:-$repo/scripts/launch_probe.sh}
SESSION_PREFIX=${SESSION_PREFIX:-}
PIPE_SESSION=${SESSION_PREFIX}slow-svreg
TRAIN_SESSION=${SESSION_PREFIX}ss-train
PROBE_SESSION=${SESSION_PREFIX}ss-probe
POLL=${POLL:-30}
STATE_DIR=${STATE_DIR:-$repo/logs/slow-svreg}
STATE=$STATE_DIR/state
py=$repo/.venv/bin/python
report() { "$py" -I "$repo/scripts/slow_svreg_report.py" "$@"; }

# where checkpoints go: this shell's environment, then .env (the launchers' precedence)
if [[ -z ${JEPA_OUT_PATH:-} && -f .env ]]; then
    JEPA_OUT_PATH=$(sed -n 's/^JEPA_OUT_PATH=//p' .env | tail -1)
fi
OUT=${JEPA_OUT_PATH:?JEPA_OUT_PATH is not set (environment or .env)}
REFERENCE_CKPT=${REFERENCE_CKPT-$OUT/active_matter-4frames-cnn-jepa-gb3050-two-scale-seed0-gb10_2026-12-11_01-00-29/ConvEncoder_29.pth}
guard_re='^([^ ]*/)?(ba)?sh ([^ ]*/)?thermal_guard\.sh( |$)'
DATE_GLOB='[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_[0-9][0-9]-[0-9][0-9]-[0-9][0-9]'

say() { echo "[$(date '+%F %T')] $*"; }
die() { say "STOPPED: $*"; state_set stopped "$*"; summary_now; exit 1; }
state_get() { [[ -f $STATE ]] && sed -n "s/^$1=//p" "$STATE" | tail -1; }
state_set() {
    mkdir -p "$STATE_DIR"; touch "$STATE"
    grep -v "^$1=" "$STATE" > "$STATE.tmp"; echo "$1=$2" >> "$STATE.tmp"; mv "$STATE.tmp" "$STATE"
}
note() { local n; n=$(state_get notes); state_set notes "${n:+$n; }$*"; say "note: $*"; }
summary_now() { [[ -f $STATE ]] && report summary "$STATE" "$STATE_DIR/summary.md" >/dev/null 2>&1 && say "summary: $STATE_DIR/summary.md"; }

# ------------------------------------------------------------------------------------------ helpers
run_dir_of() {   # newest run directory of a train.run_name, or nothing
    local d newest=
    for d in "$OUT"/*-jepa-"$1"_$DATE_GLOB; do [[ -d $d ]] && newest=$d; done
    echo "$newest"
}

wait_for_free_machine() {   # one heavy job at a time: wait for any running guard / our sessions (max 8 h)
    local waited=0
    while pgrep -af "$guard_re" >/dev/null || tmux has-session -t "=$TRAIN_SESSION" 2>/dev/null \
            || tmux has-session -t "=$PROBE_SESSION" 2>/dev/null; do
        (( waited == 0 )) && say "waiting: another heavy job / thermal guard is running"
        (( waited >= 8 * 3600 )) && die "the machine was busy for 8 h; nothing was started"
        sleep "$POLL"; waited=$(( waited + POLL ))
    done
}

# launch LAUNCHER SESSION ARGS...: start a job and wait for it. Sets LOG; returns the job's exit status
# (98: the launcher refused to start it, 99: no exit status in the log).
launch() {
    local launcher=$1 session=$2 out refused=0; shift 2
    while :; do   # a refused start (preflight: network, wandb, busy machine) is retried for up to 1 h
        wait_for_free_machine
        say "start: $(basename "$launcher") --session $session $*"
        out=$("$launcher" --session "$session" "$@" 2>&1) && break
        echo "$out" | tail -20
        refused=$(( refused + 1 ))
        (( refused >= 6 )) && { LOG=; return 98; }
        say "the launcher refused to start (attempt $refused of 6); next try in 10 min"
        sleep $(( POLL * 20 ))
    done
    LOG=$(echo "$out" | sed -n 's/^ *train log: *//p' | tail -1)
    say "log: $LOG"
    while tmux has-session -t "=$session" 2>/dev/null; do sleep "$POLL"; done
    local status
    status=$(sed -n 's/^exit status: //p' "$LOG" 2>/dev/null | tail -1)
    say "finished: exit status ${status:-unknown}"
    [[ $status =~ ^[0-9]+$ ]] || return 99
    return "$status"
}

last_val_loss() { grep -E '^Epoch [0-9]+ val loss:' "$1" 2>/dev/null | tail -1 | awk '{print $NF}'; }
is_finite() { [[ $1 =~ ^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$ ]]; }
is_oom() { grep -q -i -E 'out of memory|OutOfMemoryError' "$1" 2>/dev/null; }

# train NAME EPOCHS OVERRIDES...: train until ConvEncoder_<EPOCHS-1>.pth exists (3 attempts; later
# attempts continue from last.pt). Returns 0 done, 3 diverged (non-finite val loss), 4 out of memory, 1 failed.
train() {
    local name=$1 epochs=$2 attempt d ckpt resume status v; shift 2
    ckpt=ConvEncoder_$(( epochs - 1 )).pth
    for attempt in 1 2 3; do
        d=$(run_dir_of "$name")
        if [[ -n $d && -f $d/$ckpt ]]; then say "$name: done ($d/$ckpt)"; return 0; fi
        resume=()
        [[ -n $d && -f $d/last.pt ]] && resume=(--resume auto)
        (( ${#resume[@]} )) && say "$name: continuing $d"
        launch "$LAUNCH_TRAIN" "$TRAIN_SESSION" "${resume[@]}" --config "$CONFIG" seed=0 "perf=$PERF" \
            "train.batch_size=$BATCH" "train.num_epochs=$epochs" train.save_every=2 "train.run_name=$name" "$@"
        status=$?
        v=$(last_val_loss "$LOG")
        if [[ -n $v ]] && ! is_finite "$v"; then say "$name: val loss $v"; return 3; fi
        d=$(run_dir_of "$name")
        if (( status == 0 )) && [[ -n $d && -f $d/$ckpt ]]; then say "$name: done, last val loss $v"; return 0; fi
        if is_oom "$LOG"; then return 4; fi
        say "$name: attempt $attempt failed (status $status); retrying in 2 min"
        sleep $(( POLL * 4 ))
    done
    return 1
}

# probe KEY CHECKPOINT: development-mode probe (validation only), unless one of this checkpoint exists.
probe() {
    local key=$1 ckpt=$2 f attempt
    for attempt in 1 2; do
        if f=$(report find-probe "$OUT" "$ckpt"); then
            say "$key: probe result $f"; state_set "probe_$key" "$f"; return 0
        fi
        launch "$LAUNCH_PROBE" "$PROBE_SESSION" --checkpoint "$ckpt" 'wandb.tags=[probe,svreg,slow]'
        say "$key: probe exit status $?"
    done
    f=$(report find-probe "$OUT" "$ckpt") && { state_set "probe_$key" "$f"; return 0; }
    note "$key: the probe failed twice"
    return 1
}

# ------------------------------------------------------------------------------------------ stages
smoke() {
    [[ $(state_get smoke) == ok ]] && { BATCH=$(state_get batch); say "smoke: done earlier (batch $BATCH)"; return; }
    local b attempt status v
    for b in "$BATCH" 16; do
        BATCH=$b
        for attempt in 1 2; do
            # a 1-epoch run saves no ConvEncoder (save_every=2): it is judged by its log
            launch "$LAUNCH_TRAIN" "$TRAIN_SESSION" --config "$CONFIG" seed=0 "perf=$PERF" "train.batch_size=$b" \
                train.num_epochs=1 train.svreg.coeff=10 "train.run_name=$RUN_PREFIX-slowsvreg-smoke-l10-b$b" \
                'wandb.tags=[svreg,slow,smoke]'
            status=$?
            v=$(last_val_loss "$LOG")
            if (( status == 0 )) && is_finite "$v"; then
                say "smoke: ok at $b clips per micro-batch, val loss $v"
                state_set batch "$b"; state_set smoke ok; return
            fi
            if is_oom "$LOG"; then note "smoke: out of memory at $b clips per micro-batch"; continue 2; fi
            [[ -n $v ]] && ! is_finite "$v" && die "smoke: val loss is $v at $b clips (log $LOG)"
            say "smoke: attempt $attempt failed (status $status); retrying in 2 min"
            sleep $(( POLL * 4 ))
        done
        die "smoke failed twice at $b clips (log ${LOG:-none})"
    done
    die "smoke: out of memory at every micro-batch size tried"
}

screen() {
    local lam name status d score best= best_score=
    for lam in $LAMBDAS; do
        name=$RUN_PREFIX-slowsvreg-pool-l$lam-$( (( BATCH != 32 )) && echo "b$BATCH-")${SCREEN_EPOCHS}ep-s0
        state_set "epochs_$name" "$SCREEN_EPOCHS"
        if [[ -z $(state_get "run_$name") ]]; then
            train "$name" "$SCREEN_EPOCHS" "train.svreg.coeff=$lam" 'wandb.tags=[svreg,slow,screen]'
            status=$?
            case $status in
                0) state_set "run_$name" ok ;;
                3) state_set "run_$name" diverged; note "$name diverged" ;;
                *) state_set "run_$name" failed; note "$name failed (status $status)" ;;
            esac
        fi
        [[ $(state_get "run_$name") == ok ]] || continue
        d=$(run_dir_of "$name")
        probe "$name" "$d/ConvEncoder_$(( SCREEN_EPOCHS - 1 )).pth" || continue
        score=$(report score "$(state_get "probe_$name")" | awk '{print $3}') || continue
        say "$name: (ridge + kNN) / 2 = $score"
        if [[ -z $best ]] || awk -v a="$score" -v b="$best_score" 'BEGIN{exit !(a > b)}'; then
            best=$lam; best_score=$score
        fi
    done
    [[ -n $best ]] || die "screen: no lambda gave a usable run"
    state_set best_lambda "$best"
    say "screen: lambda $best is better ((ridge + kNN) / 2 = $best_score)"
}

final() {
    local lam name status d
    lam=$(state_get best_lambda)
    name=$RUN_PREFIX-slowsvreg-pool-l$lam-$( (( BATCH != 32 )) && echo "b$BATCH-")s0
    state_set "epochs_$name" "$FINAL_EPOCHS"
    if [[ -z $(state_get "run_$name") ]]; then
        train "$name" "$FINAL_EPOCHS" "train.svreg.coeff=$lam" 'wandb.tags=[svreg,slow,full]'
        status=$?
        case $status in
            0) state_set "run_$name" ok ;;
            3) state_set "run_$name" diverged; die "$name diverged" ;;
            *) state_set "run_$name" failed; die "$name failed after 3 attempts (status $status)" ;;
        esac
    fi
    d=$(run_dir_of "$name")
    probe "$name" "$d/ConvEncoder_$(( FINAL_EPOCHS - 1 )).pth"
}

reference() {
    [[ -n $REFERENCE_CKPT ]] || return 0
    if [[ ! -f $REFERENCE_CKPT ]]; then note "reference checkpoint not found: $REFERENCE_CKPT"; return 0; fi
    probe reference "$REFERENCE_CKPT"
}

# ------------------------------------------------------------------------------------------ main
plan() {
    cat <<EOF
Slow SVReg pipeline ($(git -C "$repo" rev-parse --short HEAD 2>/dev/null), branch $(git -C "$repo" branch --show-current 2>/dev/null))
  config $CONFIG, perf=$PERF, $BATCH clips per micro-batch (global 256), outputs under $OUT
  1. smoke      1 epoch, lambda 10 (16 clips if 32 runs out of memory)
  2. screen     lambda $LAMBDAS, $SCREEN_EPOCHS epochs each, seed 0, then a development-mode probe of epoch $(( SCREEN_EPOCHS - 1 ))
  3. final      the better lambda, $FINAL_EPOCHS epochs, development-mode probe of epoch $(( FINAL_EPOCHS - 1 ))
  4. reference  development-mode probe of ${REFERENCE_CKPT:-(skipped)}
  5. summary    $STATE_DIR/summary.md
  estimate on gb10_fast: ~0.3 h per epoch -> about 16 h in all (longer if the guard pauses the jobs)
EOF
}

case ${1:-start} in
    status)
        tmux has-session -t "=$PIPE_SESSION" 2>/dev/null && echo "running (tmux attach -t $PIPE_SESSION)" || echo "not running"
        [[ -f $STATE ]] && { echo "--- $STATE"; cat "$STATE"; }
        ls -t "$STATE_DIR"/pipeline_*.log 2>/dev/null | head -1 | xargs -r tail -5
        exit 0 ;;
    --dry-run) plan; exit 0 ;;
    start)
        if tmux has-session -t "=$PIPE_SESSION" 2>/dev/null; then
            echo "already running: tmux attach -t $PIPE_SESSION" >&2; exit 1
        fi
        [[ -f .env && -x $py ]] || { echo "error: run from a checkout with .env and .venv" >&2; exit 1; }
        mkdir -p "$STATE_DIR"
        log=$STATE_DIR/pipeline_$(date +%Y-%m-%d_%H-%M-%S).log
        env_args=()
        for v in PERF BATCH RUN_PREFIX LAMBDAS SCREEN_EPOCHS FINAL_EPOCHS REFERENCE_CKPT LAUNCH_TRAIN LAUNCH_PROBE \
                 SESSION_PREFIX POLL STATE_DIR JEPA_OUT_PATH JEPA_CACHE_PATH THE_WELL_DATA_DIR WANDB_MODE; do
            [[ -n ${!v+x} ]] && env_args+=(-e "$v=${!v}")
        done
        tmux new-session -d -s "$PIPE_SESSION" -c "$repo" "${env_args[@]}" \
            "set -o pipefail; scripts/slow_svreg_pipeline.sh --foreground 2>&1 | tee -a $log"
        plan
        echo
        echo "started in tmux session '$PIPE_SESSION'"
        echo "  log:     $log"
        echo "  watch:   tmux attach -t $PIPE_SESSION      (Ctrl-b d to leave it running)"
        echo "  status:  scripts/slow_svreg_pipeline.sh status"
        exit 0 ;;
    --foreground) ;;
    *) sed -n '2,30p' "$0"; exit 1 ;;
esac

plan
state_set commit "$(git -C "$repo" rev-parse --short HEAD 2>/dev/null)"
state_set perf "$PERF"
smoke
screen
final
reference
state_set finished "$(date '+%F %T')"
summary_now
say "all done"
