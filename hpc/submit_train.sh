#!/bin/bash
# Submit a pretraining run (from where you submit jobs): one GPU job running hpc/train.sh, plus optional
# continuation jobs for a run longer than one job's time limit.
#
#   hpc/submit_train.sh [--time TIME] [--chain N] [--name JOB_NAME] [--cpus N] [--mem SIZE]
#                       [--sbatch OPTION]... [--fresh] [--config FILE] [key=value ...]
#
#   # pipeline dry run: 200 steps, a new run directory every time
#   hpc/submit_train.sh --time 0:40:00 --name pc-dryrun --fresh train.num_epochs=1 +train.steps=200 \
#       train.report_every=20 train.run_name=hpc-dryrun 'wandb.tags=[smoke]'
#   # a full run, with up to two continuations if it hits the time limit
#   hpc/submit_train.sh --chain 2 perf=gb10_safe seed=0 train.run_name=baseline-seed0
#
# --chain N queues N more jobs. Each starts when the previous one ends (afterany) and continues the
# run only if the previous one was stopped from outside (TIMEOUT, PREEMPTED, NODE_FAIL); otherwise it
# exits at once (see hpc/run.sbatch). Resubmitting the same command later also continues the run;
# --fresh (first job only) starts a new run directory instead.
# The GPU node is PC_SBATCH_GPU of hpc/config.sh (Cloud Bursting: one A100 40 GB); --sbatch adds any
# other sbatch option (e.g. --sbatch --partition=...). Defaults: --time 1-00:00:00, --chain 0,
# --cpus 8 (the data loader uses 4 workers), --mem 64G (host RAM, not GPU memory), --name pc-train.
# Every job of a chain may use its full --time of GPU time: mind the course's GPU-hour budget.
# Everything from the first unknown argument on goes to hpc/train.sh (config overrides).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"

walltime=1-00:00:00 chain=0 name=pc-train cpus=8 mem=64G fresh=0
extra=() train_opts=()
while (( $# )); do
    case "$1" in
        --time) walltime=$2; shift 2 ;;
        --chain) chain=$2; shift 2 ;;
        --name) name=$2; shift 2 ;;
        --cpus) cpus=$2; shift 2 ;;
        --mem) mem=$2; shift 2 ;;
        --sbatch) extra+=("$2"); shift 2 ;;
        --fresh) fresh=1; shift ;;
        --config) train_opts+=(--config "$2"); shift 2 ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) break ;;
    esac
done
[[ $chain =~ ^[0-9]+$ ]] || { echo "error: --chain needs a number" >&2; exit 1; }

res=(--cpus-per-task="$cpus" --mem="$mem" --time="$walltime" --job-name="$name" ${extra[@]+"${extra[@]}"})
first=()
(( fresh )) && first=(--fresh)

id=$("$here/sbatch.sh" --gpu --parsable "${res[@]}" "$here/run.sbatch" \
     hpc/train.sh ${first[@]+"${first[@]}"} ${train_opts[@]+"${train_opts[@]}"} "$@")
id=${id%%;*}
ids=("$id")
for (( i = 1; i <= chain; i++ )); do
    id=$(PC_CONTINUE_AFTER=$id "$here/sbatch.sh" --gpu --parsable --dependency="afterany:$id" "${res[@]}" "$here/run.sbatch" \
         hpc/train.sh ${train_opts[@]+"${train_opts[@]}"} "$@")
    id=${id%%;*}
    ids+=("$id")
done

echo "submitted: ${ids[*]}  ($PC_SBATCH_GPU, --time $walltime each)"
echo "  queue:  squeue --me"
echo "  log:    tail -f $PC_LOGS/$name-${ids[0]}.out"
echo "  GPU:    srun --jobid=${ids[0]} --overlap nvidia-smi      (a GPU left idle gets the node shut down)"
echo "  cancel: scancel ${ids[*]}"
