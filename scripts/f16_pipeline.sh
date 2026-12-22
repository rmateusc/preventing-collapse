#!/usr/bin/env bash
# Two-scale + Lie augmentation with 16 frames, unattended, on this machine. One job at a time, each
# under the thermal guard of scripts/launch_train.sh / launch_probe.sh (start-up checks, tmux, logs).
#
#   0. smoke  200 steps: the 16-frame code path runs, fits in memory and gives a finite loss
#             (out of memory -> batch 4; another failure in fast mode -> gb10_safe)
#   1. run 1  "screen twoscale"   6 epochs, global batch 256
#   2. run 2  "full twoscale-u4"  30 epochs, global batch 64 (4x the optimizer updates)
#   3. run 3  "long twoscale"     60 epochs, global batch 256; only if runs 1 and 2 both trained
# After each run: development-mode probe of its last epoch (clean inputs, mean + meanstd pooling),
# scripts/export_npz.py --num-frames 16, and the course's score.py on VALIDATION. Results:
# logs/f16/results.md. The pipeline never passes --test or --final.
#
#   scripts/f16_pipeline.sh                     start in the detached tmux session 'f16', return
#   scripts/f16_pipeline.sh status              where it is
#   scripts/f16_pipeline.sh --dry-run           print the plan, start nothing
#   scripts/f16_pipeline.sh --foreground        run in this terminal (what the tmux session runs)
#   scripts/f16_pipeline.sh score KEY RUN_DIR EPOCH   probe (if needed) and score one checkpoint
#
# After a crash, a guard kill or a shutdown: run the same command again. Finished stages are skipped
# (state in logs/f16/state), an interrupted training continues from its last.pt.
# Stop: tmux kill-session -t f16, then tmux send-keys -t f16-train C-c (or f16-probe) for a running job.
#
# Settings (environment): PERF=gb10_fast BATCH=8 FRAMES=16 RUN_PREFIX=gb3050
#   For tests: LAUNCH_TRAIN, LAUNCH_PROBE, SESSION_PREFIX, POLL (s), STATE_DIR, NPZ_DIR.
set -uo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
PERF=${PERF:-gb10_fast}
BATCH=${BATCH:-8}
FRAMES=${FRAMES:-16}
RUN_PREFIX=${RUN_PREFIX:-gb3050}
CONFIG=configs/train_activematter_two_scale_lieaug.yaml
LAUNCH_TRAIN=${LAUNCH_TRAIN:-$repo/scripts/launch_train.sh}
LAUNCH_PROBE=${LAUNCH_PROBE:-$repo/scripts/launch_probe.sh}
SESSION_PREFIX=${SESSION_PREFIX:-}
PIPE_SESSION=${SESSION_PREFIX}f16
TRAIN_SESSION=${SESSION_PREFIX}f16-train
PROBE_SESSION=${SESSION_PREFIX}f16-probe
POLL=${POLL:-30}
STATE_DIR=${STATE_DIR:-$repo/logs/f16}
STATE=$STATE_DIR/state
RESULTS=$STATE_DIR/results.md
py=$repo/.venv/bin/python

# paths from this shell's environment, then .env (the launchers' precedence)
envval() { [[ -f .env ]] && sed -n "s/^$1=//p" .env | tail -1; }
OUT=${JEPA_OUT_PATH:-$(envval JEPA_OUT_PATH)}
CACHE=${JEPA_CACHE_PATH:-$(envval JEPA_CACHE_PATH)}
export THE_WELL_DATA_DIR=${THE_WELL_DATA_DIR:-$(envval THE_WELL_DATA_DIR)}   # score.py checks ids against the h5 files
[[ -n $OUT && -n $CACHE && -n $THE_WELL_DATA_DIR ]] || { echo "error: JEPA_OUT_PATH, JEPA_CACHE_PATH, THE_WELL_DATA_DIR unset" >&2; exit 1; }
NPZ_DIR=${NPZ_DIR:-$OUT/score-npz}
guard_re='^([^ ]*/)?(ba)?sh ([^ ]*/)?thermal_guard\.sh( |$)'
DATE_GLOB='[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_[0-9][0-9]-[0-9][0-9]-[0-9][0-9]'

say() { echo "[$(date '+%F %T')] $*"; }
die() { say "STOPPED: $*"; state_set stopped "$*"; exit 1; }
state_get() { [[ -f $STATE ]] && sed -n "s/^$1=//p" "$STATE" | tail -1; }
state_set() {
    mkdir -p "$STATE_DIR"; touch "$STATE"
    grep -v "^$1=" "$STATE" > "$STATE.tmp"; echo "$1=$2" >> "$STATE.tmp"; mv "$STATE.tmp" "$STATE"
}
note() { local n; n=$(state_get notes); state_set notes "${n:+$n; }$*"; say "note: $*"; }

# ------------------------------------------------------------------------------------------ helpers
run_dir_of() {   # newest run directory of a train.run_name, or nothing
    local d newest=
    for d in "$OUT"/*-jepa-"$1"_$DATE_GLOB; do [[ -d $d ]] && newest=$d; done
    echo "$newest"
}

cache_of() {     # cache_of RUN_DIR EPOCH: the probe's finished clean-input embedding cache, or nothing
    local c newest=
    for c in "$CACHE"/embeddings/"$(basename "$1")"__ConvEncoder_"$2"__clean__*; do
        [[ -f $c/COMPLETE && -f $c/train.h5 && -f $c/valid.h5 && -f $c/test.h5 ]] && newest=$c
    done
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
# (98: the launcher refused to start it 6 times, 99: no exit status in the log).
launch() {
    local launcher=$1 session=$2 out refused=0 status; shift 2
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
    status=$(sed -n 's/^exit status: //p' "$LOG" 2>/dev/null | tail -1)
    say "finished: exit status ${status:-unknown}"
    [[ $status =~ ^[0-9]+$ ]] || return 99
    return "$status"
}

last_val_loss() { grep -E '^Epoch [0-9]+ val loss:' "$1" 2>/dev/null | tail -1 | awk '{print $NF}'; }
is_finite() { [[ $1 =~ ^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$ ]]; }
is_oom() { grep -q -i -E 'out of memory|OutOfMemoryError' "$1" 2>/dev/null; }

common() {   # overrides shared by every training run
    printf '%s\n' --config "$CONFIG" "dataset.num_frames=$FRAMES" seed=0 "perf=$PERF" "train.batch_size=$BATCH"
}

# train NAME EPOCHS OVERRIDES...: train until ConvEncoder_<EPOCHS-1>.pth exists (3 attempts; later
# attempts continue from last.pt). Returns 0 done, 3 diverged (non-finite val loss), 1 failed.
train() {
    local name=$1 epochs=$2 attempt d ckpt status v; shift 2
    local resume base
    mapfile -t base < <(common)
    ckpt=ConvEncoder_$(( epochs - 1 )).pth
    for attempt in 1 2 3; do
        d=$(run_dir_of "$name")
        if [[ -n $d && -f $d/$ckpt ]]; then say "$name: done ($d/$ckpt)"; return 0; fi
        resume=()
        [[ -n $d && -f $d/last.pt ]] && { resume=(--resume auto); say "$name: continuing $d"; }
        launch "$LAUNCH_TRAIN" "$TRAIN_SESSION" "${resume[@]}" "${base[@]}" "train.num_epochs=$epochs" \
            train.save_every=2 "train.run_name=$name" "$@"
        status=$?
        v=$(last_val_loss "$LOG")
        if [[ -n $v ]] && ! is_finite "$v"; then say "$name: val loss $v"; return 3; fi
        d=$(run_dir_of "$name")
        if (( status == 0 )) && [[ -n $d && -f $d/$ckpt ]]; then say "$name: done, last val loss $v"; return 0; fi
        say "$name: attempt $attempt failed (status $status, log ${LOG:-none}); retrying in 2 min"
        sleep $(( POLL * 4 ))
    done
    return 1
}

# score KEY RUN_DIR EPOCH: development-mode probe (unless its cache exists), then score.py on validation
# for mean and meanstd pooling. Appends to results.md.
score() {
    local key=$1 d=$2 ep=$3 ckpt c attempt pool npz line
    ckpt=$d/ConvEncoder_$ep.pth
    [[ -f $ckpt ]] || { note "$key: no checkpoint $ckpt"; return 1; }
    for attempt in 1 2 3; do
        c=$(cache_of "$d" "$ep")
        [[ -n $c ]] && break
        (( attempt == 3 )) && { note "$key: the probe of epoch $ep failed twice"; return 1; }
        launch "$LAUNCH_PROBE" "$PROBE_SESSION" --checkpoint "$ckpt" --noise 0 --poolings mean,meanstd \
            "dataset.num_frames=$FRAMES" 'wandb.tags=[probe,final,f16,lie-aug]'
        say "$key: probe exit status $?"
    done
    mkdir -p "$NPZ_DIR"
    [[ -f $RESULTS ]] || printf '%s\n' \
        "# Two-scale + Lie aug, 16 frames: score.py on VALIDATION (MSE, lower is better)" "" \
        "Reference: ARGSmin (4 frames, 30 epochs, mean pooling): linear 0.1725 (0.0461 / 0.2989), kNN 0.1507 (0.0353 / 0.2661)." "" \
        "| Run | Epoch | Pooling | Linear | Linear α / ζ | λ | kNN | kNN α / ζ | k | npz |" \
        "|---|---|---|---|---|---|---|---|---|---|" > "$RESULTS"
    for pool in mean meanstd; do
        npz=$NPZ_DIR/f16-$key-ep$ep-$pool.npz
        if ! "$py" scripts/export_npz.py "$c" "$npz" --pooling "$pool" --num-frames "$FRAMES" >/dev/null; then
            note "$key: export of epoch $ep ($pool) failed"; continue
        fi
        line=$("$py" score.py "$npz" 2>&1 | awk -v p="$npz" '$1 == p')
        if [[ -z $line || $line == *invalid* ]]; then note "$key: score.py epoch $ep ($pool): ${line:-no output}"; continue; fi
        # file F linα linζ lin λ kα kζ knn k
        set -- $line
        say "$key epoch $ep $pool: linear $5 (α $3, ζ $4), kNN $9 (α $7, ζ $8)"
        echo "| $key | $ep | $pool | $5 | $3 / $4 | $6 | $9 | $7 / $8 | ${10} | $(basename "$npz") |" >> "$RESULTS"
    done
    return 0
}

# ------------------------------------------------------------------------------------------ stages
smoke() {
    if [[ $(state_get smoke) == ok ]]; then
        PERF=$(state_get perf_used); BATCH=$(state_get batch_used)
        say "smoke: done earlier ($PERF, batch $BATCH)"; return
    fi
    local p b status v perfs=("$PERF")
    [[ $PERF == gb10_safe ]] || perfs+=(gb10_safe)
    for p in "${perfs[@]}"; do
        for b in "$BATCH" 4; do
            launch "$LAUNCH_TRAIN" "$TRAIN_SESSION" --config "$CONFIG" "dataset.num_frames=$FRAMES" seed=0 "perf=$p" \
                "train.batch_size=$b" train.num_epochs=1 +train.steps=200 train.report_every=20 \
                "train.run_name=$RUN_PREFIX-f16-smoke-$p-b$b" 'wandb.tags=[final,f16,lie-aug,smoke]'
            status=$?
            v=$(last_val_loss "$LOG")
            if (( status == 0 )) && is_finite "$v"; then
                say "smoke: ok ($p, batch $b), val loss $v, log $LOG"
                PERF=$p; BATCH=$b
                state_set perf_used "$p"; state_set batch_used "$b"; state_set smoke ok; return
            fi
            if is_oom "$LOG"; then note "smoke: out of memory ($p, batch $b)"; continue; fi
            note "smoke: failed ($p, batch $b, status $status, val loss ${v:-none}, log ${LOG:-none})"
            continue 2   # not memory: the next perf setting
        done
    done
    die "smoke failed in every setting tried"
}

# stage KEY NAME EPOCHS OVERRIDES...: train, then probe and score the last epoch. 0 if it trained.
stage() {
    local key=$1 name=$2 epochs=$3 status d; shift 3
    if [[ -z $(state_get "run_$key") ]]; then
        state_set "name_$key" "$name"
        train "$name" "$epochs" "$@"
        status=$?
        case $status in
            0) state_set "run_$key" ok ;;
            3) state_set "run_$key" diverged; note "$name diverged" ;;
            *) state_set "run_$key" failed; note "$name failed after 3 attempts" ;;
        esac
    fi
    [[ $(state_get "run_$key") == ok ]] || return 1
    d=$(run_dir_of "$name")
    state_set "dir_$key" "$d"
    if [[ -z $(state_get "scored_$key") ]]; then
        score "$key" "$d" $(( epochs - 1 )) && state_set "scored_$key" yes
    fi
    return 0
}

plan() {
    cat <<EOF
Two-scale + Lie aug, $FRAMES frames ($(git -C "$repo" rev-parse --short HEAD 2>/dev/null), branch $(git -C "$repo" branch --show-current 2>/dev/null))
  config $CONFIG, dataset.num_frames=$FRAMES, perf=$PERF, batch $BATCH, seed 0, outputs under $OUT
  0. smoke  200 steps (batch 4 if out of memory; gb10_safe if fast mode fails)
  1. r1     $RUN_PREFIX-final-twoscale-lie-f16-6ep-s0     6 epochs, global batch 256
  2. r2     $RUN_PREFIX-final-twoscale-lie-u4-f16-s0      30 epochs, global batch 64
  3. r3     $RUN_PREFIX-final-twoscale-lie-f16-60ep-s0    60 epochs, global batch 256 (only if r1 and r2 trained)
  after each: probe of the last epoch, score.py on validation (mean, meanstd) -> $RESULTS
EOF
}

case ${1:-start} in
    status)
        tmux has-session -t "=$PIPE_SESSION" 2>/dev/null && echo "running (tmux attach -t $PIPE_SESSION)" || echo "not running"
        [[ -f $STATE ]] && { echo "--- $STATE"; cat "$STATE"; }
        [[ -f $RESULTS ]] && { echo "--- $RESULTS"; cat "$RESULTS"; }
        ls -t "$STATE_DIR"/pipeline_*.log 2>/dev/null | head -1 | xargs -r tail -5
        exit 0 ;;
    --dry-run) plan; exit 0 ;;
    score)
        (( $# == 4 )) || { echo "usage: $0 score KEY RUN_DIR EPOCH" >&2; exit 2; }
        score "$2" "$3" "$4"; exit $? ;;
    start)
        if tmux has-session -t "=$PIPE_SESSION" 2>/dev/null; then
            echo "already running: tmux attach -t $PIPE_SESSION" >&2; exit 1
        fi
        [[ -f .env && -x $py ]] || { echo "error: run from a checkout with .env and .venv" >&2; exit 1; }
        mkdir -p "$STATE_DIR"
        log=$STATE_DIR/pipeline_$(date +%Y-%m-%d_%H-%M-%S).log
        env_args=()
        for v in PERF BATCH FRAMES RUN_PREFIX LAUNCH_TRAIN LAUNCH_PROBE SESSION_PREFIX POLL STATE_DIR NPZ_DIR \
                 JEPA_OUT_PATH JEPA_CACHE_PATH THE_WELL_DATA_DIR WANDB_MODE; do
            [[ -n ${!v+x} ]] && env_args+=(-e "$v=${!v}")
        done
        tmux new-session -d -s "$PIPE_SESSION" -c "$repo" "${env_args[@]}" \
            "set -o pipefail; scripts/f16_pipeline.sh --foreground 2>&1 | tee -a $log"
        plan
        echo
        echo "started in tmux session '$PIPE_SESSION'"
        echo "  log:     $log"
        echo "  watch:   tmux attach -t $PIPE_SESSION      (Ctrl-b d to leave it running)"
        echo "  status:  scripts/f16_pipeline.sh status"
        exit 0 ;;
    --foreground) ;;
    *) sed -n '2,26p' "$0"; exit 1 ;;
esac

plan
state_set commit "$(git -C "$repo" rev-parse --short HEAD 2>/dev/null)"
smoke
stage r1 "$RUN_PREFIX-final-twoscale-lie-f16-6ep-s0" 6 'wandb.tags=[final,screen,f16,lie-aug,twoscale]'; ok1=$?
stage r2 "$RUN_PREFIX-final-twoscale-lie-u4-f16-s0" 30 train.target_global_batch_size=64 \
    'wandb.tags=[final,full,f16,lie-aug,twoscale-u4]'; ok2=$?
(( ok1 == 0 && ok2 == 0 )) || die "run 3 not started: run 1 $(state_get run_r1), run 2 $(state_get run_r2)"
stage r3 "$RUN_PREFIX-final-twoscale-lie-f16-60ep-s0" 60 'wandb.tags=[final,long,f16,lie-aug,twoscale]'
state_set finished "$(date '+%F %T')"
say "all done: $RESULTS"
