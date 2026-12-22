#!/bin/bash
# Submit the final-week experiments of docs/final_experiments.md (from where you submit jobs). A thin
# layer over hpc/submit_train.sh: it fixes configs, overrides, run names, tags and time limits, so
# every run of the plan is launched the same way.
#
#   hpc/submit_final.sh list                              # the experiment table
#   hpc/submit_final.sh [--dry-run] smoke ID|STAGE...     # 200 steps: does the code path run on the GPU?
#   hpc/submit_final.sh [--dry-run] screen ID|STAGE...    # 6 epochs, seed 0
#   hpc/submit_final.sh [--dry-run] full ID [SEED...]     # 30 epochs (default seed 0)
#   hpc/submit_final.sh [--dry-run] long ID [SEED...]     # 60 epochs (default seed 0)
#   hpc/submit_final.sh [--dry-run] probe RUN [EPOCH...]  # development-mode probe (validation only)
#
#   hpc/submit_final.sh smoke new                  # every new code path, about 5 GPU-minutes each
#   hpc/submit_final.sh screen s1                  # the first screening wave
#   hpc/submit_final.sh full conjoint
#   hpc/submit_final.sh probe $USER-final-conjoint-s0
#
# --dry-run prints the commands instead of running them (nothing is submitted).
# Run names (train.run_name):  screen  $USER-final-<id>-6ep-s0
#                              full    $USER-final-<id>-s<seed>
#                              long    $USER-final-<id>-60ep-s<seed>
#                              smoke   $USER-final-smoke-<id>
# A 6-, 30- and 60-epoch run of one id are different experiments (each has its own cosine schedule),
# so they have different names; hpc/train.sh refuses to continue a run name whose config differs.
# screen, full and long are submitted without --fresh: a requeued job, a --chain continuation and the
# same command typed again all continue from last.pt, and a finished run is left alone.
# Time limits assume the H200 (0.30 s per step at batch 8; hpc/README.md "Torch"). On the A100 of
# Cloud Bursting a step takes about 1.8 times as long and the batch-32 runs do not fit in 40 GB:
# pass PC_FINAL_TIME_SCALE=2 for the time limits, and run the b32 ids on Torch only.
# probe hands over to hpc/submit_svreg.sh probe, which works for any run name; the runs are tagged
# [probe,final], not [probe,svreg].
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"

C=configs
# id | stage | config | overrides (space separated; none may contain a space)
EXPERIMENTS="
vicreg            ref  $C/train_activematter_fall26.yaml      -
twoscale          ref  $C/train_activematter_fall26.yaml      +model.loss=two_scale
twoscale-b32      s1   $C/train_activematter_fall26.yaml      +model.loss=two_scale train.batch_size=32
twoscale-lie-b32  s2   $C/train_activematter_conjoint.yaml    model.dims=[16,32,64,128,128]
conjoint          s2   $C/train_activematter_conjoint.yaml    -
twoscale-u4       s2   $C/train_activematter_fall26.yaml      +model.loss=two_scale train.target_global_batch_size=64
twoscale-lie-u4   abl  $C/train_activematter_conjoint.yaml    model.dims=[16,32,64,128,128] train.batch_size=8 train.target_global_batch_size=64
svreg-clip        s1   $C/train_activematter_svreg_clip.yaml  -
svreg-clip-rand   s1   $C/train_activematter_svreg_clip.yaml  train.svreg.directions=random
svreg-tok-eig     s1   $C/train_activematter_svreg.yaml       train.svreg.level=tokens train.svreg.directions=eig
infonce-pool      s1   $C/train_activematter_infonce.yaml     -
aninfonce-pool    s1   $C/train_activematter_infonce.yaml     train.infonce.anisotropic=true
infonce-tok       s1   $C/train_activematter_infonce.yaml     train.infonce.level=tokens train.batch_size=8
barlow            s1   $C/train_activematter_barlow.yaml      -
byol              s1   $C/train_activematter_byol.yaml        -
twoscale-mean     abl  $C/train_activematter_fall26.yaml      +model.loss=two_scale train.clip_stats=mean
twoscale-c2       abl  $C/train_activematter_fall26.yaml      +model.loss=two_scale train.clip_coeff=2
conjoint-b8       a100w $C/train_activematter_conjoint.yaml    train.batch_size=8
conjoint-b8-u4    a100w $C/train_activematter_conjoint.yaml    train.batch_size=8 train.target_global_batch_size=64
conjoint-b8-u4-nosym a100w $C/train_activematter_conjoint.yaml    train.batch_size=8 train.target_global_batch_size=64 train.lie_aug.enabled=false
conjoint-b8-u4-n025 a100w $C/train_activematter_conjoint.yaml    train.batch_size=8 train.target_global_batch_size=64 train.noise_std=0.25
conjoint-b8-u4-c2 a100w $C/train_activematter_conjoint.yaml    train.batch_size=8 train.target_global_batch_size=64 train.clip_coeff=2
twoscale-b16      a100 $C/train_activematter_fall26.yaml      +model.loss=two_scale train.batch_size=16
svreg-clip-b16    a100 $C/train_activematter_svreg_clip.yaml  train.batch_size=16
infonce-pool-b16  a100 $C/train_activematter_infonce.yaml     train.batch_size=16
aninfonce-pool-b16 a100 $C/train_activematter_infonce.yaml    train.infonce.anisotropic=true train.batch_size=16
twoscale-n0       noise $C/train_activematter_fall26.yaml     +model.loss=two_scale train.noise_std=0
twoscale-n025     noise $C/train_activematter_fall26.yaml     +model.loss=two_scale train.noise_std=0.25
vicreg-n0         noise $C/train_activematter_fall26.yaml     train.noise_std=0
"
# Stage noise: the input noise of training. Every other row trains with the reference train.noise_std=1.0
# and is scored on clean inputs; these rows train two-scale without noise and with a quarter of it, and
# VICReg without noise as the baseline at the same setting. Batch 8: they fit the A100.
# Stage abl: ablations of the two-scale criterion at batch 8 (clip vector without the std half; clip
# weight 2, which is also the weight batch 16 gives through clip_scale_by_n).
# conjoint-b8: the conjoint run at 8 clips per micro-batch (18.5 GB at this width on the A100).
# conjoint-b8-u4: the same at global batch 64 (4 times the updates), and its ablations: without the Lie
# augmentation (nosym), a quarter of the input noise (n025), clip weight 2 (c2).
# Stage a100: the batch-32 experiments at 16 clips per micro-batch, which fits the 40 GB A100 of Cloud
# Bursting (batch 8 used 12.3 GB). They are different experiments from the b32 ids, with their own names.
# ids whose code path is new on this branch (the smoke group "new")
NEW="twoscale-b32 svreg-clip svreg-tok-eig infonce-pool aninfonce-pool infonce-tok barlow byol conjoint"

scale=${PC_FINAL_TIME_SCALE:-1}
SMOKE_TIME=0:30:00
SCREEN_EPOCHS=6;  SCREEN_HOURS=2    # 6 epochs ~ 0.9 h on the H200 at reference width
FULL_EPOCHS=30;   FULL_HOURS=6      # 30 epochs ~ 4.3 h
LONG_EPOCHS=60;   LONG_HOURS=11     # 60 epochs ~ 8.7 h
WIDE_FACTOR=3                       # 1.5x width (conjoint) was 1.7 times slower on the A100; 3 leaves room for batch 32
CHAIN=2                             # continuation jobs; one with nothing to continue exits within seconds

die() { echo "error: $*" >&2; exit 1; }
usage() { sed -n '2,30p' "$0"; }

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

quote() {
    if [[ $1 =~ ^[A-Za-z0-9_./:=+,@%-]+$ ]]; then printf '%s' "$1"
    else printf "'%s'" "${1//\'/\'\\\'\'}"
    fi
}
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

# lookup ID: sets config and overrides=(); fails for an unknown id.
lookup() {
    local id stage rest
    while read -r id stage config rest; do
        if [[ $id == "$1" ]]; then
            overrides=()
            if [[ $rest != - ]]; then
                set -f   # an override such as model.dims=[16,32] is not a file pattern
                # shellcheck disable=SC2206  # the table's overrides contain no spaces
                overrides=($rest)
                set +f
            fi
            return 0
        fi
    done <<<"$EXPERIMENTS"
    return 1
}
# expand ARG...: ids, with a stage name (ref, s1, s2) or "new" replaced by its ids. Result in ids=().
expand() {
    local arg id stage rest found
    ids=()
    for arg in "$@"; do
        if [[ $arg == new ]]; then
            # shellcheck disable=SC2206
            ids+=($NEW); continue
        fi
        found=0
        while read -r id stage rest; do
            [[ -n $id ]] || continue
            if [[ $id == "$arg" || $stage == "$arg" ]]; then ids+=("$id"); found=1; fi
        done <<<"$EXPERIMENTS"
        (( found )) || die "unknown experiment or stage '$arg' (hpc/submit_final.sh list)"
    done
}
# hours ID BASE: the time limit of a run, as H:00:00 (wider model and PC_FINAL_TIME_SCALE included).
hours() {
    local h=$2
    [[ $1 == conjoint* ]] && h=$(( h * WIDE_FACTOR ))
    h=$(( h * scale ))
    (( h <= 47 )) || h=47   # stay inside the 48 h QoS
    echo "$h:00:00"
}
# submit ID NAME EPOCHS HOURS TAG SEED
submit() {
    local id=$1 name=$2 epochs=$3 base=$4 tag=$5 seed=$6
    lookup "$id" || die "unknown experiment '$id' (hpc/submit_final.sh list)"
    run submit_train.sh --time "$(hours "$id" "$base")" --chain "$CHAIN" --name "pc-${name#"$user"-}" \
        --config "$config" ${overrides[@]+"${overrides[@]}"} "train.num_epochs=$epochs" "seed=$seed" \
        perf=gb10_safe train.save_every=2 "train.run_name=$name" "wandb.tags=[final,$tag,$id]"
    (( dry_run )) || echo "  probe it with: hpc/submit_final.sh probe $name"
}
seeds() {
    for s in "$@"; do [[ $s =~ ^[0-9]+$ ]] || die "seed '$s' is not a number ($sub takes ONE id, then seeds)"; done
}

case $sub in
    list)
        printf '%-18s %-5s %-40s %s\n' id stage config overrides
        while read -r id stage config rest; do
            [[ -z $id ]] || printf '%-18s %-5s %-40s %s\n' "$id" "$stage" "$config" "$rest"
        done <<<"$EXPERIMENTS"
        ;;
    smoke)
        (( $# )) || die "smoke needs experiment ids or a group: hpc/submit_final.sh smoke new"
        expand "$@"
        for id in "${ids[@]}"; do
            lookup "$id"
            # --fresh: a new run directory every time. --no-requeue: a requeued --fresh job would start over.
            run submit_train.sh --time "$SMOKE_TIME" --name "pc-final-smoke-$id" --sbatch --no-requeue --fresh \
                --config "$config" ${overrides[@]+"${overrides[@]}"} train.num_epochs=1 +train.steps=200 \
                train.report_every=20 seed=0 perf=gb10_safe "train.run_name=$user-final-smoke-$id" \
                "wandb.tags=[final,smoke,$id]"
        done
        ;;
    screen)
        (( $# )) || die "screen needs experiment ids or a stage: hpc/submit_final.sh screen s1"
        expand "$@"
        for id in "${ids[@]}"; do
            submit "$id" "$user-final-$id-${SCREEN_EPOCHS}ep-s0" "$SCREEN_EPOCHS" "$SCREEN_HOURS" screen 0
        done
        ;;
    full|long)
        (( $# )) || die "$sub needs an experiment id: hpc/submit_final.sh $sub conjoint [SEED...]"
        id=$1; shift
        (( $# )) || set -- 0
        seeds "$@"
        for seed in "$@"; do
            if [[ $sub == full ]]; then submit "$id" "$user-final-$id-s$seed" "$FULL_EPOCHS" "$FULL_HOURS" full "$seed"
            else submit "$id" "$user-final-$id-${LONG_EPOCHS}ep-s$seed" "$LONG_EPOCHS" "$LONG_HOURS" long "$seed"
            fi
        done
        ;;
    probe)
        flags=()
        (( dry_run )) && flags=(--dry-run)
        PC_PROBE_TAG=final exec "$here/submit_svreg.sh" ${flags[@]+"${flags[@]}"} probe "$@"
        ;;
    *) die "unknown subcommand '$sub' (list, smoke, screen, full, long, probe)" ;;
esac
