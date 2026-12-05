#!/usr/bin/env bash
# Start JEPA pretraining on this machine: detached tmux session + thermal guard + .env.
#
#   scripts/launch_train.sh [--resume [auto|RUN_DIR|last.pt]] [--config FILE] [--session NAME]
#                           [--entry MODULE] [key=value ...]
#
#   scripts/launch_train.sh                      # the full run with configs/train_activematter_fall26.yaml
#   scripts/launch_train.sh --resume [same overrides]   # continue this run's newest checkpoint
#   scripts/launch_train.sh train.num_epochs=1 +train.steps=200 train.run_name=smoke 'wandb.tags=[smoke]'
#
# Everything after the options is passed to `python -m preventing_collapse.train` as config overrides.
# --entry MODULE runs another entry point with the same checks, guard and logging (it must accept
# `CONFIG [args] --preflight`); scripts/launch_probe.sh uses it for preventing_collapse.probe.
# Guard thresholds (deg C) can be changed with GUARD_HOT / GUARD_COOL / GUARD_KILL (default 90 / 86 / 94).
# Before anything starts, the same start-up checks as the training run are executed in the foreground
# (dataset, output path, resume checkpoint, wandb login when online), so mistakes show up here and
# not inside the detached session.
# Watch:  tmux attach -t jepa-train     (detach again with Ctrl-b d)
# Stop:   tmux send-keys -t jepa-train C-c     (the guard then also stops the training process)
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
config=configs/train_activematter_fall26.yaml
session=jepa-train
entry=preventing_collapse.train
resume=()
while (( $# )); do
    case "$1" in
        --resume)
            if [[ $# -ge 2 && $2 != --* && $2 != *=* ]]; then resume=(--resume "$2"); shift 2
            else resume=(--resume auto); shift; fi ;;
        --config) config=$2; shift 2 ;;
        --session) session=$2; shift 2 ;;
        --entry) entry=$2; shift 2 ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) break ;;
    esac
done

cd "$repo"
[[ -f .env ]] || { echo "error: no .env; run scripts/setup_local.sh DATASET_ROOT first" >&2; exit 1; }
[[ -x .venv/bin/python ]] || { echo "error: no .venv; run 'uv sync' first" >&2; exit 1; }
py=$repo/.venv/bin/python   # the uv-managed interpreter, run directly: `uv run` would re-sync the live venv

# one heavy job at a time on this machine
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "error: tmux session '$session' already exists (tmux attach -t $session)" >&2; exit 1
fi
# (a process RUNNING a thermal_guard.sh, this project's or another one's - not one that merely mentions it)
guard_re='^([^ ]*/)?(ba)?sh ([^ ]*/)?thermal_guard\.sh( |$)'
if pgrep -af "$guard_re" >/dev/null; then
    echo "error: a thermal guard (and so probably a heavy job) is already running:" >&2
    pgrep -af "$guard_re" >&2
    exit 1
fi
apps=$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null || true)
[[ -z $apps ]] || echo "warning: other processes are using the GPU: $apps" >&2

mkdir -p logs
stamp=$(date +%Y-%m-%d_%H-%M-%S)
kind=${entry##*.}          # train, probe, ...: prefix of the log file
log=logs/${kind}_$stamp.log
guard_log=logs/guard_$stamp.log
train_args=(-m "$entry" "$config" "$@" "${resume[@]}")
printf -v train_cmd '%q ' "$py" "${train_args[@]}"
printf -v guard_cmd '%q ' scripts/thermal_guard.sh --hot "${GUARD_HOT:-90}" --cool "${GUARD_COOL:-86}" --kill "${GUARD_KILL:-94}" --log "$guard_log" --

# Variables that decide where data is read and results are written. The preflight below sees them
# from this shell; tmux starts the job in the tmux SERVER's environment, so they are passed on
# explicitly. Precedence is therefore the same in both: this shell's environment, then .env, then
# the config defaults.
pass_vars=(THE_WELL_DATA_DIR JEPA_OUT_PATH JEPA_CACHE_PATH
           WANDB_MODE WANDB_ENTITY WANDB_PROJECT WANDB_RUN_GROUP WANDB_NAME WANDB_TAGS)
env_args=()
for v in "${pass_vars[@]}"; do
    [[ -n ${!v:-} ]] && env_args+=(-e "$v=${!v}")
done

echo "preflight checks ..."
quiet() { grep -v -e 'FutureWarning' -e 'warnings.warn' -e '@register_model' || true; }
if ! out=$("$py" "${train_args[@]}" --preflight 2>&1 </dev/null); then
    echo "$out" | quiet >&2
    echo "error: preflight failed, nothing was started" >&2
    exit 1
fi
echo "$out" | quiet | sed -n '/^preflight ok/,$p'

tmux new-session -d -s "$session" -c "$repo" "${env_args[@]}" \
    "set -o pipefail; $guard_cmd $train_cmd 2>&1 | tee -i $log; echo \"exit status: \$?\" | tee -a $log"

echo "started tmux session '$session'"
echo "  command:   $train_cmd"
echo "  train log: $repo/$log"
echo "  guard log: $repo/$guard_log"
echo "  attach:    tmux attach -t $session"
