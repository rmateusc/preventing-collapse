#!/bin/bash
# Download The Well "active_matter" (~52 GB) to $THE_WELL_DATA_DIR/active_matter. Runs INSIDE the
# container, as a CPU job (never on the login node, never in a GPU job):
#
#   hpc/submit_setup.sh --download          (after the environment build), or on its own:
#   hpc/sbatch.sh --cpu --cpus-per-task=4 --mem=8G --time=8:00:00 --job-name=pc-download hpc/run.sbatch hpc/download_data.sh
#
# Same download as scripts/download_well.sh; extra arguments go to `hf download` (e.g.
# --include 'data/valid/*'). Rerunning it resumes / skips files that are complete.
set -euo pipefail
dest=$THE_WELL_DATA_DIR/active_matter
mkdir -p "$dest"
echo "[download] polymathic-ai/active_matter -> $dest"
hf download polymathic-ai/active_matter --repo-type dataset --local-dir "$dest" "$@"
for split in train valid test; do
    echo "[download] $split: $(find "$dest/data/$split" -name '*.hdf5' 2>/dev/null | wc -l) hdf5 files"
done
du -sh "$dest/data"
