#!/usr/bin/env bash
# Download The Well "active_matter" dataset from Hugging Face.
#
# Usage:
#   ./download_well.sh [LOCAL_DIR]
#
# LOCAL_DIR defaults to /scratch/$USER/data on Torch, else ~/datasets/active_matter.
# Runs through `uv run --no-sync hf` (never re-syncs a live environment) so the project venv does not need to be activated.
set -euo pipefail

if [[ -n "${1:-}" ]]; then
    local_dir="$1"
elif [[ -d /scratch ]]; then
    local_dir="/scratch/$USER/data/active_matter"
else
    local_dir="$HOME/datasets/active_matter"
fi

mkdir -p "$local_dir"
cd "$(dirname "$0")"

exec uv run --no-sync hf download polymathic-ai/active_matter \
    --repo-type dataset \
    --local-dir "$local_dir" \
    "${@:2}"
