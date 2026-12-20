#!/bin/bash
# Score every encoder our probe has already embedded with the course's score.py (validation MSE).
#
# The probe (python -m preventing_collapse.probe, or hpc/submit_final.sh probe RUN) saves each
# checkpoint's frozen feature maps in $JEPA_CACHE_PATH/embeddings/<run>__<encoder>__clean__<hash>/.
# For each such folder this script writes score.py's .npz with scripts/export_npz.py, once with mean
# pooling and once with mean+std pooling, then runs score.py on all of them. No GPU, no encoder.
#
# Run it inside the container on a CPU node (not on the login node):
#   hpc/shell.sh --cpu --cpus 8 --mem 32G --time 2:00:00
#   scripts/score_all.sh                    # every clean cache
#   scripts/score_all.sh twoscale vicreg    # only caches whose name contains one of these words
#   scripts/score_all.sh --test RUN_WORD    # TEST split: final numbers only, once per chosen encoder
#
# Output: $PC_SCRATCH/score/<name>-{mean,meanstd}.npz and one table per call in
# $PC_SCRATCH/score/score_<split>_<date>.txt. Existing .npz files are reused, not rewritten.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cache=${JEPA_CACHE_PATH:-${PC_SCRATCH:-/scratch/$USER/preventing-collapse}/dataset_cache}/embeddings
out=${PC_SCORE_DIR:-${PC_SCRATCH:-/scratch/$USER/preventing-collapse}/score}
py=${PC_PYTHON:-python}

test_flag=()
if [[ ${1:-} == --test ]]; then
    test_flag=(--test); shift
    (( $# )) || { echo "--test needs at least one name filter: the test split is for the chosen encoders only" >&2; exit 2; }
fi
filters=("$@")

[[ -d $cache ]] || { echo "no embedding cache at $cache (set JEPA_CACHE_PATH)" >&2; exit 1; }
[[ -n ${THE_WELL_DATA_DIR:-} ]] || { echo "THE_WELL_DATA_DIR is not set: run inside hpc/shell.sh" >&2; exit 1; }
mkdir -p "$out"

files=()
for dir in "$cache"/*__clean__*/; do
    dir=${dir%/}
    base=$(basename "$dir")
    if (( ${#filters[@]} )); then
        keep=0
        for w in "${filters[@]}"; do [[ $base == *"$w"* ]] && keep=1; done
        (( keep )) || continue
    fi
    if [[ ! -f $dir/train.h5 || ! -f $dir/valid.h5 || ! -f $dir/test.h5 ]]; then
        echo "skip $base: train/valid/test .h5 not all there (probe not finished?)"
        continue
    fi
    # active_matter-4frames-cnn-jepa-RUN_2026-12-17_12-18-17__ConvEncoder_29__clean__HASH -> RUN-e29
    frames=$(sed -nE 's/.*-([0-9]+)frames-.*/\1/p' <<<"$base")
    frames=${frames:-4}
    run=$(sed -E 's/^active_matter-[0-9]+frames-cnn-jepa-//; s/_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9-]+__/__/' <<<"$base")
    run=${run%%__clean__*}
    epoch=$(sed -nE 's/.*__ConvEncoder_([0-9]+)$/\1/p' <<<"$run")
    name=${run%%__*}
    [[ -n $epoch ]] && name=$name-e$epoch
    (( frames != 4 )) && [[ $name != *f$frames* ]] && name=$name-f$frames
    for pooling in mean meanstd; do
        f=$out/$name-$pooling.npz
        if [[ ! -f $f ]]; then
            echo "export $name ($pooling, $frames frames)"
            "$py" "$repo/scripts/export_npz.py" "$dir" "$f" --pooling "$pooling" --num-frames "$frames" >/dev/null
        fi
        files+=("$(basename "$f")")
    done
done

(( ${#files[@]} )) || { echo "no matching caches under $cache" >&2; exit 1; }
split=val; (( ${#test_flag[@]} )) && split=test
table=$out/score_${split}_$(date +%Y%m%d-%H%M%S).txt
cd "$out"
"$py" "$repo/score.py" ${test_flag[@]+"${test_flag[@]}"} "${files[@]}" | tee "$table"
echo "table saved to $table"
