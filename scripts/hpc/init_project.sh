#!/bin/bash
# Create missing directories only; does not clone, download, or install anything.
set -euo pipefail
if [[ "${1:-}" == --help ]]; then
    echo 'Usage: PROJECT_ROOT=/scratch/$USER/dl_project bash scripts/hpc/init_project.sh'
    exit 0
fi
(($# == 0)) || { echo 'No positional arguments accepted' >&2; exit 2; }
[[ $(uname -s) == Linux ]] || { echo 'Run on HPC Linux, not the local Mac' >&2; exit 1; }
PROJECT_ROOT="${PROJECT_ROOT:-/scratch/${USER:?USER is required}/dl_project}"
mkdir -p "$PROJECT_ROOT"/{env,data,logs,checkpoints,dataset_cache,embeddings,evaluation,provenance}
df -h "$PROJECT_ROOT"
echo 'Check scratch quota as well as filesystem free space before installing/downloading.'
echo "Initialized directories under $PROJECT_ROOT; existing contents preserved."
