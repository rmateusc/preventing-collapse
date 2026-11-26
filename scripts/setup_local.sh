#!/usr/bin/env bash
# One-time local setup: make an already-downloaded The Well dataset visible in the layout the
# code expects, and write a .env with this machine's paths. Nothing is copied or modified in
# the dataset directory; only a symlink inside this repository (git-ignored) is created.
#
#   scripts/setup_local.sh DATASET_ROOT [DATASET_NAME]
#
# DATASET_ROOT is the directory that contains data/{train,valid,test}/*.hdf5.
# The code reads $THE_WELL_DATA_DIR/<DATASET_NAME>/data/<split>, so this creates
#   <repo>/data/the_well/<DATASET_NAME> -> DATASET_ROOT      and sets THE_WELL_DATA_DIR=<repo>/data/the_well
# An existing .env is left untouched.
set -euo pipefail

root=${1:?usage: scripts/setup_local.sh DATASET_ROOT [DATASET_NAME]}
name=${2:-active_matter}
repo=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$root" && pwd)

[[ -d $root/data/train ]] || { echo "error: $root/data/train not found" >&2; exit 1; }
mkdir -p "$repo/data/the_well"
ln -sfn "$root" "$repo/data/the_well/$name"
echo "linked $repo/data/the_well/$name -> $root"

if [[ -e $repo/.env ]]; then
    echo ".env already exists, not changed"
else
    sed "s|__REPO__|$repo|g" "$repo/.env.example" > "$repo/.env"
    echo "wrote $repo/.env"
fi
