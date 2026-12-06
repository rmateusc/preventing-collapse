#!/bin/bash
# Start or continue a pretraining run. Runs INSIDE the container; hpc/submit_train.sh submits it.
#
#   hpc/train.sh [--fresh] [--config FILE] [key=value ...]
#
# Without --fresh: if $JEPA_OUT_PATH holds a checkpoint of this run (same config and overrides, so the
# same run name: <dataset>-<frames>frames-<model>-<objective>-<train.run_name>), the newest one is
# continued (`--resume auto`); if there is none, the run starts; if that run already finished, nothing
# happens (exit 0). That makes resubmitting the same command the whole recovery plan after a
# timeout, preemption or node failure. A checkpoint whose saved config differs (other seed, lr, ...)
# stops the job with the differences listed: give a new experiment its own train.run_name, or pass
# --fresh to start a new run directory regardless. An explicit `--resume PATH` is passed on as given.
# Options of this script come first; everything else goes to `python -m preventing_collapse.train`.
set -euo pipefail
config=configs/train_activematter_fall26.yaml
fresh=0
while (( $# )); do
    case "$1" in
        --fresh) fresh=1; shift ;;
        --config) config=$2; shift 2 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) break ;;
    esac
done
py=${PC_PYTHON:-python}
args=(-m preventing_collapse.train "$config" "$@")
explicit=0
for a in "$@"; do [[ $a == --resume || $a == --resume=* ]] && explicit=1; done

resume=()
if (( explicit )); then
    echo "[train] --resume given explicitly: passed on unchanged"
elif (( ! fresh )); then
    # The start-up checks with --resume auto decide. The two messages matched here come from
    # preventing_collapse/resume.py (tests/test_hpc_scripts.py fails if they change there).
    status=0
    out=$("$py" "${args[@]}" --resume auto --preflight 2>&1) || status=$?
    if (( status == 0 )); then
        echo "$out" | sed -n '/^preflight ok/,$p'
        echo "[train] continuing the newest checkpoint of this run"
        resume=(--resume auto)
    elif grep -qF "already completed all" <<<"$out"; then
        grep -F "already completed all" <<<"$out"
        echo "[train] this run is complete; nothing to do"
        exit 0
    elif grep -qF -- "--resume auto: no checkpoint of run" <<<"$out"; then
        echo "[train] no checkpoint of this run under ${JEPA_OUT_PATH:-<unset>}: starting it"
    else
        echo "$out" >&2
        echo "[train] error: start-up checks failed, nothing was started" >&2
        exit 1
    fi
else
    echo "[train] --fresh: starting a new run directory"
fi

printf -v cmd '%q ' "$py" "${args[@]}" "${resume[@]}"
echo "[train] $cmd"
exec "$py" "${args[@]}" "${resume[@]}"
