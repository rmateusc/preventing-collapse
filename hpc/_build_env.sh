#!/bin/bash
# Runs INSIDE the container with the overlay writable; started by hpc/setup_env.sbatch, never by hand.
# Installs uv, a uv-managed Python and the locked venv into /ext3, and writes /ext3/env.sh, the one
# file every job sources to get the environment.
set -euo pipefail
: "${PC_REPO:?}" "${PC_UV_BIN:?}" "${PC_BUILD_TMP:?}"

mkdir -p /ext3/bin
cp "$PC_UV_BIN" /ext3/bin/uv

cat > /ext3/env.sh <<'EOF'
# Sourced by every job (hpc/container.sh). Written by hpc/_build_env.sh.
export PATH=/ext3/venv/bin:/ext3/bin:$PATH
export VIRTUAL_ENV=/ext3/venv UV_PROJECT_ENVIRONMENT=/ext3/venv
export UV_PYTHON_INSTALL_DIR=/ext3/uv-python UV_PYTHON_PREFERENCE=only-managed
# The overlay is read-only in jobs: a plain `uv run` / `uv sync` must never try to re-sync it.
export UV_NO_SYNC=1 UV_FROZEN=1
export PYTHONUNBUFFERED=1
unset PYTHONHOME PYTHONPATH
EOF
source /ext3/env.sh

# Downloads and build files on node-local disk, not on scratch and not in the overlay.
export UV_CACHE_DIR=$PC_BUILD_TMP/uv-cache TMPDIR=$PC_BUILD_TMP UV_LINK_MODE=copy
# Compile .pyc files now: the overlay is read-only later, so Python could not cache them.
export UV_COMPILE_BYTECODE=1
# Compute nodes can have a slow route to GitHub's release downloads (the uv-managed Python) and to PyPI:
# uv's default 30 s read timeout failed the Python download on Torch (2026-12-09). Wait longer, retry more.
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600} UV_HTTP_RETRIES=${UV_HTTP_RETRIES:-8}
# env.sh tells jobs never to sync; this build is the one place that does.
unset UV_NO_SYNC

cd "$PC_REPO"
echo "[build] uv $(uv --version)"
uv python install                          # the version in .python-version
uv sync --frozen                           # exactly uv.lock; editable install of this clone
python - <<'EOF'
import sys, torch, physics_jepa, preventing_collapse
print(f"[build] python {sys.version.split()[0]}, torch {torch.__version__} (CUDA runtime {torch.version.cuda})")
print(f"[build] preventing_collapse from {preventing_collapse.__file__}")
EOF
df -h /ext3 | tail -n 1 | awk '{print "[build] overlay: " $3 " used, " $4 " free of " $2}'
