#!/bin/bash
# Submit a pretraining run (login node): one GPU job running hpc/train.sh, plus optional
# continuation jobs for a run longer than one job's time limit.
#
#   hpc/submit_train.sh [--gpu TYPES] [--time TIME] [--chain N] [--name JOB_NAME] [--cpus N]
#                       [--mem SIZE] [--sbatch OPTION]... [--fresh] [--config FILE] [key=value ...]
#
#   # pipeline dry run: 200 steps on an L40S, a new run directory every time
#   hpc/submit_train.sh --gpu l40s --time 0:40:00 --name pc-dryrun --fresh train.num_epochs=1 +train.steps=200 \
#       train.report_every=20 train.run_name=hpc-dryrun 'wandb.tags=[smoke]'
#   # a full run, with up to two continuations if it hits the time limit
#   hpc/submit_train.sh --chain 2 perf=gb10_safe seed=0 train.run_name=baseline-seed0
#
# --chain N queues N more jobs. Each starts when the previous one ends (afterany) and continues the
# run only if the previous one was stopped from outside (TIMEOUT, PREEMPTED, NODE_FAIL); otherwise it
# exits at once (see hpc/run.sbatch). Resubmitting the same command later also continues the run;
# --fresh (first job only) starts a new run directory instead.
# Defaults: --gpu "$PC_GPU" (hpc/config.sh), --time 1-00:00:00 (keep it <= 2 days), --chain 0,
# --cpus 8 (the data loader uses 4 workers), --mem 64G (host RAM, not GPU memory), --name pc-train.
# Everything from the first unknown argument on goes to hpc/train.sh (config overrides).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"

gpu=$PC_GPU walltime=1-00:00:00 chain=0 name=pc-train cpus=8 mem=64G fresh=0
extra=() train_opts=()
while (( $# )); do
    case "$1" in
        --gpu) gpu=$2; shift 2 ;;
        --time) walltime=$2; shift 2 ;;
        --chain) chain=$2; shift 2 ;;
        --name) name=$2; shift 2 ;;
        --cpus) cpus=$2; shift 2 ;;
        --mem) mem=$2; shift 2 ;;
        --sbatch) extra+=("$2"); shift 2 ;;
        --fresh) fresh=1; shift ;;
        --config) train_opts+=(--config "$2"); shift 2 ;;
        -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
        *) break ;;
    esac
done
[[ $chain =~ ^[0-9]+$ ]] || { echo "error: --chain needs a number" >&2; exit 1; }

res=(--gres=gpu:1 --constraint="$gpu" --cpus-per-task="$cpus" --mem="$mem" --time="$walltime" --job-name="$name"
     ${extra[@]+"${extra[@]}"})
first=()
(( fresh )) && first=(--fresh)

id=$("$here/sbatch.sh" --parsable "${res[@]}" "$here/run.sbatch" \
     hpc/train.sh ${first[@]+"${first[@]}"} ${train_opts[@]+"${train_opts[@]}"} "$@")
id=${id%%;*}
ids=("$id")
for (( i = 1; i <= chain; i++ )); do
    id=$(PC_CONTINUE_AFTER=$id "$here/sbatch.sh" --parsable --dependency="afterany:$id" "${res[@]}" "$here/run.sbatch" \
         hpc/train.sh ${train_opts[@]+"${train_opts[@]}"} "$@")
    id=${id%%;*}
    ids+=("$id")
done

echo "submitted: ${ids[*]}  (GPU '$gpu', --time $walltime each)"
echo "  queue:  squeue --me"
echo "  log:    tail -f $PC_LOGS/$name-${ids[0]}.out"
echo "  GPU:    srun --jobid=${ids[0]} --overlap nvidia-smi      (Torch cancels GPU jobs under ~60% utilization for 2 h)"
echo "  cancel: scancel ${ids[*]}"
