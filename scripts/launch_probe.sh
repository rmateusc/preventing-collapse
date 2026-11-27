#!/usr/bin/env bash
# Probe a frozen encoder on this machine: detached tmux session + thermal guard + .env, exactly like
# scripts/launch_train.sh (same start-up checks, one heavy job at a time, same log locations).
#
#   scripts/launch_probe.sh --checkpoint checkpoints/<run>_<date>/ConvEncoder_<epoch>.pth [key=value ...]
#   scripts/launch_probe.sh                          # randomly initialised encoder (reference point)
#   scripts/launch_probe.sh --checkpoint CKPT --shuffle-labels      # control: permuted training labels
#   scripts/launch_probe.sh --checkpoint CKPT ft.num_epochs=20 'wandb.tags=[probe]'
#
# Options of the launcher itself (--config FILE, --session NAME) must come first; everything else is
# passed to `python -m preventing_collapse.probe` (see its --help: --checkpoint, --seed,
# --shuffle-labels, --name, config overrides).
# Watch:  tmux attach -t jepa-probe      Logs: logs/probe_<date>.log, logs/guard_<date>.log
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
launcher_opts=()
while (( $# )); do
    case "$1" in
        --config|--session) launcher_opts+=("$1" "$2"); shift 2 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) break ;;
    esac
done
has_session=0
for a in "${launcher_opts[@]}"; do [[ $a == --session ]] && has_session=1; done
(( has_session )) || launcher_opts+=(--session jepa-probe)
exec "$here/launch_train.sh" --entry preventing_collapse.probe "${launcher_opts[@]}" "$@"
