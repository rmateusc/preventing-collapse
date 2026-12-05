#!/bin/bash
#SBATCH --job-name=pc-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/preventing-collapse/logs/%x-%j.out
# Build the Python environment into an Apptainer overlay on scratch. A CPU job on purpose: nothing
# here needs a GPU, and a GPU held idle through an install trips Torch's utilization rule.
#
#   hpc/sbatch.sh hpc/setup_env.sbatch              # build, or finish an interrupted build
#   hpc/sbatch.sh hpc/setup_env.sbatch --rebuild    # start again from an empty overlay
#
# Steps (each skipped when already done, so a rerun after a failure is quick):
#   1. copy NYU's empty overlay template to $PC_ENV/overlay.ext3
#   2. download the uv binary on the host (the CUDA images have no curl)
#   3. inside the container, writable: uv, Python (.python-version) and `uv sync --frozen` into
#      /ext3/venv, i.e. exactly the versions in uv.lock, with this clone installed in editable mode
#   4. record the image in $PC_ENV/sif_path (jobs use it) and the result in $PC_ENV/build_info.txt
# Opening the overlay writable fails ("in use" / "resource busy") while any job has it open:
# wait until no job of this project is running.
# The editable install points at this clone's path: moving the clone means rebuilding.
set -euo pipefail
repo=${PC_REPO:-${SLURM_SUBMIT_DIR:-}}
[[ -f $repo/hpc/config.sh ]] || { echo "error: cannot find the repository; submit with hpc/sbatch.sh from the clone" >&2; exit 1; }
source "$repo/hpc/config.sh"

rebuild=0
[[ ${1:-} == --rebuild ]] && rebuild=1
echo "[setup] $(date -Is) on $(hostname), job ${SLURM_JOB_ID:-none}"
echo "[setup] repo $PC_REPO ($(git -C "$PC_REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "[setup] image $PC_SIF"
echo "[setup] overlay $PC_OVERLAY"
[[ -f $PC_SIF ]] || { echo "error: image not found: $PC_SIF (ls /share/apps/images/)" >&2; exit 1; }
mkdir -p "$PC_ENV/downloads" "$PC_CACHE"

# 1. overlay
if (( rebuild )) || [[ ! -f $PC_OVERLAY ]]; then
    [[ -f $PC_OVERLAY_TEMPLATE ]] || { echo "error: overlay template not found: $PC_OVERLAY_TEMPLATE (ls /share/apps/overlay-fs-ext3/)" >&2; exit 1; }
    echo "[setup] new overlay from $PC_OVERLAY_TEMPLATE"
    rm -f "$PC_ENV/sif_path" "$PC_ENV/build_info.txt"    # no job may use a half-built environment
    gunzip -c "$PC_OVERLAY_TEMPLATE" > "$PC_OVERLAY.tmp"
    mv "$PC_OVERLAY.tmp" "$PC_OVERLAY"
fi

# 2. uv, pinned to the release that wrote uv.lock
uv_dir=$PC_ENV/downloads/uv-$PC_UV_VERSION
if [[ ! -x $uv_dir/uv ]]; then
    echo "[setup] downloading uv $PC_UV_VERSION"
    curl -LsSf "https://astral.sh/uv/$PC_UV_VERSION/install.sh" | env UV_INSTALL_DIR="$uv_dir" UV_NO_MODIFY_PATH=1 sh
fi

# 3. install, inside the container with the overlay writable. Build caches go to node-local disk.
# Under --fakeroot the container's $HOME is not yours, hence absolute paths and explicit binds.
tmp=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/pc-build-${SLURM_JOB_ID:-$$}
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
export PC_UV_BIN=$uv_dir/uv PC_BUILD_TMP=$tmp
start=$(date +%s)
apptainer exec --fakeroot --overlay "$PC_OVERLAY:rw" \
    --bind "$tmp" --bind "/scratch/$USER" --bind "$PC_REPO" "$PC_SIF" \
    bash "$PC_REPO/hpc/_build_env.sh"

# 4. only now may jobs use it
echo "$PC_SIF" > "$PC_ENV/sif_path"
{
    echo "built:      $(date -Is) on $(hostname), job ${SLURM_JOB_ID:-none}, $(( ($(date +%s) - start) / 60 )) min"
    echo "image:      $PC_SIF"
    echo "commit:     $(git -C "$PC_REPO" rev-parse HEAD 2>/dev/null || echo '?')"
    echo "uv.lock:    $(sha256sum "$PC_REPO/uv.lock" | cut -c1-16)"
    echo "uv:         $PC_UV_VERSION"
} > "$PC_ENV/build_info.txt"
cat "$PC_ENV/build_info.txt"
echo "[setup] done. Check on a GPU: hpc/sbatch.sh --gres=gpu:1 --constraint=l40s --time=0:15:00 --job-name=pc-smoke hpc/run.sbatch python hpc/smoke_test.py"
