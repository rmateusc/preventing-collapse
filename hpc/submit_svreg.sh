#!/bin/bash
# Submit the SVReg experiments of issue #4 (from where you submit jobs). A thin layer over
# hpc/submit_train.sh (training) and hpc/sbatch.sh + hpc/run.sbatch (probes): it only fixes the
# overrides, run names, tags and time limits, so every run of the plan is launched the same way.
#
#   hpc/submit_svreg.sh [--dry-run] smoke                      # stage 1: 200 steps per level
#   hpc/submit_svreg.sh [--dry-run] screen ID|STAGE...         # stage 2: 6 epochs, seed 0
#   hpc/submit_svreg.sh [--dry-run] full ID SEED...            # stage 3: 30 epochs
#   hpc/submit_svreg.sh [--dry-run] probe RUN [EPOCH...]       # development-mode probe (validation only)
#   hpc/submit_svreg.sh [--dry-run] final-probe RUN [EPOCH...] # TEST split: final table only
#   hpc/submit_svreg.sh list                                   # the experiment table
#
#   hpc/submit_svreg.sh screen 2a                        # vicreg tok-l10 pool-l10 both-l10
#   hpc/submit_svreg.sh screen 2b-pool                   # pool-l1 pool-l100 pool-axes-l10 pool-t03-l10
#   hpc/submit_svreg.sh full pool-l10 0 1 2
#   hpc/submit_svreg.sh probe $USER-svreg-pool-l10-6ep-s0        # last saved epoch
#   hpc/submit_svreg.sh probe $USER-svreg-pool-l10-6ep-s0 1 3 5  # one job per epoch
#
# --dry-run prints the commands instead of running them (nothing is submitted).
# Run names (train.run_name):  screen  $USER-svreg-<id>-6ep-s0   ($USER-vicreg-6ep-s0 for the reference)
#                              full    $USER-svreg-<id>-s<seed>
#                              smoke   $USER-svreg-smoke-<level>
# Screens and full runs have different names on purpose: the 6-epoch and the 30-epoch run of one
# id are different experiments (own cosine schedule), and hpc/train.sh refuses to continue a run
# name whose saved config differs.
# Continuing: screen and full are submitted without --fresh, so a requeued job (spot preemption,
# `#SBATCH --requeue` in hpc/run.sbatch), a --chain continuation and the same command typed again
# all continue from last.pt; a finished run is left alone. smoke uses --fresh and --no-requeue.
# probe and final-probe jobs are submitted with --no-requeue (a probe does not continue: it would start over).
# RUN of probe is the train.run_name (or a run directory). A run that was continued has several
# run directories (one per start); the encoder files are looked up in all of them.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"

# --- the experiments -------------------------------------------------------------------------------
# id             stage    level   coeff  directions  target_std   ("-": not an SVReg run / the config's value)
EXPERIMENTS="
vicreg           2a       -       -      -           -
tok-l10          2a       tokens  10     random      -
pool-l10         2a       pooled  10     random      -
both-l10         2a       both    10     random      -
tok-l1           2b-tok   tokens  1      random      -
tok-l100         2b-tok   tokens  100    random      -
tok-axes-l10     2b-tok   tokens  10     axes        -
pool-l1          2b-pool  pooled  1      random      -
pool-l100        2b-pool  pooled  100    random      -
pool-axes-l10    2b-pool  pooled  10     axes        -
pool-t03-l10     2b-pool  pooled  10     random      0.3
both-l1          2b-both  both    1      random      -
both-l100        2b-both  both    100    random      -
both-axes-l10    2b-both  both    10     axes        -
both-t03-l10     2b-both  both    10     random      0.3
"
SMOKE_LEVELS="tokens pooled both"
SVREG_CONFIG=configs/train_activematter_svreg.yaml
VICREG_CONFIG=configs/train_activematter_fall26.yaml
# Measured on the A100: ~16 min per epoch plus ~1 min validation.
SMOKE_TIME=0:30:00        # 200 steps (~2 min) + start-up + one validation pass
SCREEN_EPOCHS=6
SCREEN_TIME=2:30:00       # 6 epochs ~ 1.7 h
FULL_EPOCHS=30
FULL_TIME=11:00:00        # 30 epochs ~ 8-9.5 h
FULL_CHAIN=2              # continuation jobs; one that has nothing to continue exits within seconds
PROBE_TIME=2:00:00        # as hpc/README.md section 8 (not measured on the A100 yet)
PROBE_CONFIG=$VICREG_CONFIG   # the probe only reads dataset / model / ft, the same in both configs

die() { echo "error: $*" >&2; exit 1; }
usage() { sed -n '2,31p' "$0"; }

dry_run=0
while (( $# )); do
    case "$1" in
        --dry-run|-n) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option $1 (options come before the subcommand; see --help)" ;;
        *) break ;;
    esac
done
(( $# )) || { usage >&2; exit 2; }
sub=$1; shift
user=${USER:?USER is not set}

# One argument, quoted only if the shell needs it (so the dry run can be pasted back).
quote() {
    if [[ $1 =~ ^[A-Za-z0-9_./:=+,@%-]+$ ]]; then printf '%s' "$1"
    else printf "'%s'" "${1//\'/\'\\\'\'}"
    fi
}
# run SCRIPT ARGS...: hpc/SCRIPT with ARGS, or with --dry-run its command line as typed from the
# clone (paths inside hpc/ shown relative to it).
run() {
    local script=$1 a; shift
    if (( dry_run )); then
        printf 'hpc/%s' "$script"
        for a in "$@"; do printf ' '; quote "${a/#"$here"\//hpc/}"; done
        printf '\n'
    else
        "$here/$script" "$@"
    fi
}

# lookup ID: sets level, coeff, directions, target; fails for an unknown id.
lookup() {
    local id stage
    while read -r id stage level coeff directions target; do
        [[ $id == "$1" ]] && return 0
    done <<<"$EXPERIMENTS"
    return 1
}
# expand ARG...: ids, with a stage name (2a, 2b-pool, ...) replaced by its ids. Result in ids=().
expand() {
    local arg id stage rest found
    ids=()
    for arg in "$@"; do
        found=0
        while read -r id stage rest; do
            [[ -n $id ]] || continue
            if [[ $id == "$arg" || $stage == "$arg" ]]; then ids+=("$id"); found=1; fi
        done <<<"$EXPERIMENTS"
        (( found )) || die "unknown experiment or stage '$arg' (hpc/submit_svreg.sh list)"
    done
}
# train_args ID: config and the overrides that define the experiment. Result in targs=().
train_args() {
    lookup "$1" || die "unknown experiment '$1' (hpc/submit_svreg.sh list)"
    if [[ $level == - ]]; then
        targs=(--config "$VICREG_CONFIG")
    else
        targs=(--config "$SVREG_CONFIG" "train.svreg.level=$level" "train.svreg.coeff=$coeff"
               "train.svreg.directions=$directions")
        [[ $target == - ]] || targs+=("train.svreg.target_std=$target")
    fi
}
# run_name ID SUFFIX: $USER-svreg-<id>-<suffix>, $USER-vicreg-<suffix> for the reference.
run_name() {
    if [[ $1 == vicreg ]]; then echo "$user-vicreg-$2"; else echo "$user-svreg-$1-$2"; fi
}

# Run directories of a run name: <JEPA_OUT_PATH>/<dataset>-<n>frames-<model>-<objective>-<run name>_<date>
# (physics_jepa/train.py), newest name last. Result in dirs=().
DATE_GLOB='[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_[0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
run_dirs() {
    local d
    dirs=()
    if [[ -d $1 ]]; then dirs=("${1%/}"); return; fi
    # shellcheck disable=SC2231  # DATE_GLOB is a pattern: it must stay unquoted
    for d in "$JEPA_OUT_PATH"/*-jepa-"$1"_$DATE_GLOB "$JEPA_OUT_PATH"/"$1"_$DATE_GLOB; do
        [[ -d $d ]] && dirs+=("$d")
    done
    return 0
}
# Epochs with a saved encoder (ConvEncoder_<epoch>.pth, written after every train.save_every-th
# epoch; epochs count from 0, so save_every=2 gives 1, 3, 5, ...) in dirs, sorted. Result in saved=().
saved_epochs() {
    local d f e
    saved=()
    for d in "${dirs[@]}"; do
        for f in "$d"/ConvEncoder_*.pth; do
            e=${f##*/ConvEncoder_}; e=${e%.pth}
            [[ -f $f && $e =~ ^[0-9]+$ ]] && saved+=("$e")
        done
    done
    (( ${#saved[@]} )) || return 0
    # shellcheck disable=SC2207
    saved=($(printf '%s\n' "${saved[@]}" | sort -n | uniq))
}

submit_probes() {
    local final=$1 run=${2:-} d e f n job tags flag=() files
    [[ -n $run ]] || die "$sub needs a run name: hpc/submit_svreg.sh $sub RUN [EPOCH...]"
    shift 2
    run_dirs "$run"
    if (( ${#dirs[@]} == 0 )); then
        die "no run directory of '$run' under $JEPA_OUT_PATH (looked for *-jepa-${run}_<date>)." \
            "RUN is the train.run_name, e.g. $user-svreg-pool-l10-6ep-s0; see: ls $JEPA_OUT_PATH"
    fi
    saved_epochs
    if (( ${#saved[@]} == 0 )); then
        die "no ConvEncoder_<epoch>.pth in ${dirs[*]} (encoders are saved after every train.save_every-th" \
            "epoch: has the run reached epoch 2?)"
    fi
    (( $# )) || set -- "${saved[${#saved[@]}-1]}"                    # default: the last saved epoch
    files=()
    for e in "$@"; do
        [[ $e =~ ^[0-9]+$ ]] || die "epoch '$e' is not a number (saved epochs: ${saved[*]})"
        n=0
        for d in "${dirs[@]}"; do
            if [[ -f $d/ConvEncoder_$e.pth ]]; then f=$d/ConvEncoder_$e.pth; n=$(( n + 1 )); fi
        done
        (( n > 0 )) || die "no ConvEncoder_$e.pth for '$run' (saved epochs: ${saved[*]})"
        if (( n > 1 )); then
            die "ConvEncoder_$e.pth exists in $n run directories of '$run':$(printf '\n  %s' "${dirs[@]}")" \
                $'\n'"pass the run directory itself: hpc/submit_svreg.sh $sub <directory> $e"
        fi
        files+=("$f")
    done
    # PC_PROBE_TAG: the study tag (hpc/submit_final.sh sets "final": its probes are not SVReg probes)
    tags="wandb.tags=[probe,${PC_PROBE_TAG:-svreg}]"
    if (( final )); then
        flag=(--final)
        tags="wandb.tags=[probe,${PC_PROBE_TAG:-svreg},final]"
        {
            echo "WARNING: final-probe evaluates on the TEST split. The project brief allows that only for the"
            echo "         final table, once per encoder, after every choice (level, lambda, epoch) has been made"
            echo "         with 'probe' (validation only). ${#files[@]} job(s): $run, epoch(s) $*"
        } >&2
    fi
    for f in "${files[@]}"; do
        e=${f##*/ConvEncoder_}; e=${e%.pth}
        job=pc-probe-${run##*/}
        job=${job/#pc-probe-$user-/pc-probe-}
        (( final )) && job=$job-final
        # --no-requeue: a probe does not continue from a checkpoint; a requeued one would start over.
        run sbatch.sh --gpu --cpus-per-task=8 --mem=64G --time="$PROBE_TIME" --no-requeue --job-name="${job:0:60}-e$e" \
            "$here/run.sbatch" python -m preventing_collapse.probe "$PROBE_CONFIG" \
            --checkpoint "$f" ${flag[@]+"${flag[@]}"} "$tags"
    done
}

case $sub in
    list)
        printf '%-15s %-8s %-7s %-6s %-11s %s\n' id stage level coeff directions target_std
        while read -r id stage level coeff directions target; do
            [[ -z $id ]] || printf '%-15s %-8s %-7s %-6s %-11s %s\n' "$id" "$stage" "$level" "$coeff" "$directions" "$target"
        done <<<"$EXPERIMENTS"
        ;;
    smoke)
        (( $# == 0 )) || die "smoke takes no arguments"
        for level in $SMOKE_LEVELS; do
            # --fresh: a new run directory every time. --no-requeue: a requeued --fresh job would start over.
            run submit_train.sh --time "$SMOKE_TIME" --name "pc-svreg-smoke-$level" --sbatch --no-requeue --fresh \
                --config "$SVREG_CONFIG" train.num_epochs=1 +train.steps=200 train.report_every=20 \
                seed=0 perf=gb10_safe "train.run_name=$user-svreg-smoke-$level" "train.svreg.level=$level" \
                "wandb.tags=[svreg,smoke]"
        done
        ;;
    screen)
        (( $# )) || die "screen needs experiment ids or a stage: hpc/submit_svreg.sh screen 2a"
        expand "$@"
        for id in "${ids[@]}"; do
            train_args "$id"
            name=$(run_name "$id" "${SCREEN_EPOCHS}ep-s0")
            run submit_train.sh --time "$SCREEN_TIME" --name "pc-${name#"$user"-}" "${targs[@]}" \
                "train.num_epochs=$SCREEN_EPOCHS" seed=0 perf=gb10_safe train.save_every=2 \
                "train.run_name=$name" "wandb.tags=[svreg,screen]"
            (( dry_run )) || echo "  probe it with: hpc/submit_svreg.sh probe $name"
        done
        ;;
    full)
        (( $# >= 2 )) || die "full needs an experiment id and at least one seed: hpc/submit_svreg.sh full pool-l10 0 1 2"
        id=$1; shift
        train_args "$id"
        for seed in "$@"; do
            [[ $seed =~ ^[0-9]+$ ]] || die "seed '$seed' is not a number (full takes ONE id, then seeds)"
        done
        for seed in "$@"; do
            name=$(run_name "$id" "s$seed")
            run submit_train.sh --time "$FULL_TIME" --chain "$FULL_CHAIN" --name "pc-${name#"$user"-}" "${targs[@]}" \
                "train.num_epochs=$FULL_EPOCHS" "seed=$seed" perf=gb10_safe train.save_every=2 \
                "train.run_name=$name" "wandb.tags=[svreg,full]"
            (( dry_run )) || echo "  probe it with: hpc/submit_svreg.sh probe $name"
        done
        ;;
    probe) submit_probes 0 "$@" ;;
    final-probe) submit_probes 1 "$@" ;;
    *) die "unknown subcommand '$sub' (smoke, screen, full, probe, final-probe, list)" ;;
esac
