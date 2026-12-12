#!/bin/bash
# Stage 3, revised: Slow SVReg with a TWO-SIDED penalty, lambda 10, 30 epochs, then a development-mode probe.
# Why: in the 6-epoch screens the floor was met by stretching 1-2 directions (clip erank 1.5-1.8, mean
# projected std about 2 in training). two_sided also penalizes spread above the target.
# Collapse gate: if the clip erank (repr/val_pooled/ctx/erank) is below GATE_ERANK at any of the first
# GATE_EPOCHS validation epochs, the run is stopped (the earlier SVReg runs sat at 1.0-1.8 from epoch 0).
#
#   tmux new-session -d -s svreg2s scripts/svreg_two_sided_run.sh     (log: logs/slow-svreg/two_sided_*.log)
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=${NAME:-gb3050-slowsvreg2s-pool-l10-30ep-s0}
GATE_ERANK=${GATE_ERANK:-3}
GATE_EPOCHS=${GATE_EPOCHS:-5}
OUT=/home/deepfake/geri/preventing-collapse/checkpoints
mkdir -p logs/slow-svreg
LOGF=logs/slow-svreg/two_sided_$(date +%Y-%m-%d_%H-%M-%S).log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGF"; }

say "start $NAME: two_sided, lambda 10, 32 clips per micro-batch, 30 epochs, gate erank >= $GATE_ERANK for epochs 0..$((GATE_EPOCHS-1))"
out=$(scripts/launch_train.sh --session ss-train --config configs/train_activematter_slow_svreg.yaml seed=0 perf=gb10_fast \
      train.batch_size=32 train.num_epochs=30 train.save_every=2 train.svreg.coeff=10 train.svreg.two_sided=true \
      "train.run_name=$NAME" 'wandb.tags=[svreg,slow,two-sided]' 2>&1) || { echo "$out" | tail -20 >> "$LOGF"; say "launcher refused to start"; exit 1; }
TLOG=$(echo "$out" | sed -n 's/^ *train log: *//p' | tail -1)
say "train log: $TLOG"

stopped=
checked=-1
while tmux has-session -t "=ss-train" 2>/dev/null; do
    sleep 60
    ep=$(grep -E '^Epoch [0-9]+ val loss:' "$TLOG" 2>/dev/null | tail -1 | awk '{print $2}')
    [[ -z $ep || $ep -le $checked ]] && continue
    if (( ep < GATE_EPOCHS )); then
        e=$(.venv/bin/python -I scripts/svreg_clip_erank.py "$NAME" 2>/dev/null | awk -v ep="$ep" '$1 == ep {print $2}' | tail -1)
        [[ -z $e ]] && continue          # not in wandb yet: look again next minute
        say "epoch $ep: clip erank $e"
        if awk -v e="$e" -v g="$GATE_ERANK" 'BEGIN {exit !(e < g)}'; then
            say "COLLAPSE GATE: clip erank $e < $GATE_ERANK at epoch $ep; stopping the run"
            tmux send-keys -t ss-train C-c; stopped=1
        fi
    else
        say "epoch $ep done (past the gate)"
    fi
    checked=$ep
done
status=$(sed -n 's/^exit status: //p' "$TLOG" 2>/dev/null | tail -1)
say "training finished: exit status ${status:-unknown}"
[[ -n $stopped ]] && { say "STOPPED by the collapse gate"; exit 0; }
[[ $status == 0 ]] || { say "training failed; no probe"; exit 1; }

run_dir=$(ls -d "$OUT"/*-jepa-"$NAME"_2* 2>/dev/null | tail -1)
ckpt=$run_dir/ConvEncoder_29.pth
[[ -f $ckpt ]] || { say "no $ckpt; no probe"; exit 1; }
say "probe (development mode, validation only): $ckpt"
out=$(scripts/launch_probe.sh --session ss-probe --checkpoint "$ckpt" 'wandb.tags=[probe,svreg,slow,two-sided]' 2>&1) || { echo "$out" | tail -20 >> "$LOGF"; say "probe launcher refused"; exit 1; }
PLOG=$(echo "$out" | sed -n 's/^ *\(train\|probe\) log: *//p' | tail -1)
while tmux has-session -t "=ss-probe" 2>/dev/null; do sleep 60; done
f=$(.venv/bin/python -I scripts/slow_svreg_report.py find-probe "$OUT" "$ckpt") && \
    say "probe done: $f  ridge/kNN/score: $(.venv/bin/python -I scripts/slow_svreg_report.py score "$f")" || say "probe result not found (log $PLOG)"
say "done"
