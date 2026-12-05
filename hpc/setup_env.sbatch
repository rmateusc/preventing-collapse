#!/bin/bash
#SBATCH --job-name=pc-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/preventing-collapse/logs/%x-%j.out
# Build the Python environment into an Apptainer overlay on scratch. A CPU job on purpose: nothing
# here needs a GPU, and an idle GPU gets the job shut down (Cloud Bursting) or cancelled (Torch).
#
#   hpc/submit_setup.sh                                  # usual way: this job plus a GPU smoke test
#   hpc/sbatch.sh --cpu hpc/setup_env.sbatch             # this job alone
#   hpc/sbatch.sh --cpu hpc/setup_env.sbatch --rebuild   # start again from an empty overlay
#
# Steps (each skipped when already done, so a rerun after a failure is quick):
#   1. copy NYU's empty overlay template to $PC_ENV/overlay.ext3
#   2. download the uv binary on the host (the CUDA images have no curl)
#   3. find out how this cluster opens an overlay writable (with --fakeroot, or without)
#   4. inside the container, writable: uv, Python (.python-version) and `uv sync --frozen` into
#      /ext3/venv, i.e. exactly the versions in uv.lock, with this clone installed in editable mode
#   5. record the image in $PC_ENV/sif_path (jobs use it) and the result in $PC_ENV/build_info.txt
# Opening the overlay writable fails ("in use" / "resource busy") while any job has it open:
# wait until no job of this project is running.
# The editable install points at this clone's path: moving the clone means rebuilding.
set -euo pipefail
repo=${PC_REPO:-${SLURM_SUBMIT_DIR:-}}
[[ -f $repo/hpc/config.sh ]] || { echo "error: cannot find the repository; submit with hpc/sbatch.sh from the clone" >&2; exit 1; }
source "$repo/hpc/config.sh"

rebuild=0
[[ ${1:-} == --rebuild ]] && rebuild=1
sif=$(pc_find_sif)
echo "[setup] $(date -Is) on $(hostname), job ${SLURM_JOB_ID:-none}"
echo "[setup] repo $PC_REPO ($(git -C "$PC_REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "[setup] runtime $PC_APPTAINER ($("$PC_APPTAINER" --version 2>/dev/null || echo 'not found'))"
echo "[setup] image ${sif:-<none found>}"
echo "[setup] overlay $PC_OVERLAY"
command -v "$PC_APPTAINER" >/dev/null || { echo "error: neither apptainer nor singularity found on $(hostname)" >&2; exit 1; }
[[ -n $sif && -f $sif ]] || { echo "error: no image found; set PC_SIF in hpc/config.sh (ls /share/apps/images/)" >&2; exit 1; }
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

# Build files go to node-local disk; the container sees only this folder and the clone.
tmp=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/pc-build-${SLURM_JOB_ID:-$$}
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
cp "$uv_dir/uv" "$tmp/uv"

# 3. Apptainer without setuid needs --fakeroot to write into the overlay (Torch); a setuid
# installation may refuse --fakeroot and write without it. Try both, in that order.
rw=()
if "$PC_APPTAINER" exec --fakeroot --overlay "$PC_OVERLAY:rw" "$sif" true >"$tmp/probe.log" 2>&1; then
    rw=(--fakeroot)
elif "$PC_APPTAINER" exec --overlay "$PC_OVERLAY:rw" "$sif" true >>"$tmp/probe.log" 2>&1; then
    rw=()
else
    echo "error: cannot open the overlay writable, with or without --fakeroot:" >&2
    cat "$tmp/probe.log" >&2
    echo "(\"in use\" / \"resource busy\": a job still has it open; wait until none of this project's jobs runs)" >&2
    exit 1
fi
echo "[setup] overlay opened writable ${rw[*]:+with }${rw[*]:-without --fakeroot}"

# 4. install. Under --fakeroot the container's $HOME is not yours, hence absolute paths and explicit binds.
export PC_UV_BIN=$tmp/uv PC_BUILD_TMP=$tmp
start=$(date +%s)
"$PC_APPTAINER" exec ${rw[@]+"${rw[@]}"} --overlay "$PC_OVERLAY:rw" --bind "$tmp" --bind "$PC_REPO" "$sif" \
    bash "$PC_REPO/hpc/_build_env.sh"

# 5. only now may jobs use it
echo "$sif" > "$PC_ENV/sif_path"
{
    echo "built:      $(date -Is) on $(hostname), job ${SLURM_JOB_ID:-none}, $(( ($(date +%s) - start) / 60 )) min"
    echo "image:      $sif"
    echo "runtime:    $PC_APPTAINER ${rw[*]:-}"
    echo "commit:     $(git -C "$PC_REPO" rev-parse HEAD 2>/dev/null || echo '?')"
    echo "uv.lock:    $(sha256sum "$PC_REPO/uv.lock" | cut -c1-16)"
    echo "uv:         $PC_UV_VERSION"
} > "$PC_ENV/build_info.txt"
cat "$PC_ENV/build_info.txt"
echo "[setup] done"
