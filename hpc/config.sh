# Settings and paths for running this repository on NYU Torch. Sourced by every hpc/ script, on the
# login node and again inside the container, so jobs and interactive shells see the same values.
#
# A value already in the environment wins over the default below: change one for a single command
# (`PC_GPU=h100 hpc/submit_train.sh ...`) or for good in ~/.bashrc on Torch.
# Background for every choice here: the Torch getting-started guide (see hpc/README.md).

# --- edit once ---------------------------------------------------------------------------------
# Slurm project account; every job needs one (`my_slurm_accounts` lists yours). Falls back to
# SBATCH_ACCOUNT, so `export SBATCH_ACCOUNT=torch_pr_xxx_yyy` in ~/.bashrc works too.
: "${PC_ACCOUNT:=${SBATCH_ACCOUNT:-}}"
# Job e-mails. PC_MAIL= (set, but empty): no e-mails. (Not named MAIL: bash uses that for the local mail spool.)
: "${PC_MAIL=$USER@nyu.edu}"
: "${PC_MAIL_TYPE:=BEGIN,END,FAIL}"
# GPU types a training job may use (a Slurm --constraint; never set --partition on Torch).
# fp32 training: l40s is the easiest to get. Values: l40s, a100, h100, h200.
: "${PC_GPU:=l40s|a100|h100}"

# --- container ---------------------------------------------------------------------------------
# The image only provides the OS: torch's PyPI wheel (torch 2.15.0, CUDA 13.2 runtime) brings its own
# CUDA libraries and nothing here compiles CUDA code, so the image's CUDA version does not have to match.
# This one has git (the tracker records commit / diff of every run) and python3 / xvfb / GL libraries.
# The overlay remembers the image it was built in ($PC_ENV/sif_path); jobs use that one.
: "${PC_SIF:=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}"
# Empty overlay to copy (one torch venv is ~7 GB; `ls /share/apps/overlay-fs-ext3` for other sizes).
: "${PC_OVERLAY_TEMPLATE:=/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz}"
# The uv release used to build the environment (the one that wrote uv.lock).
: "${PC_UV_VERSION:=0.13.8}"

# --- paths -------------------------------------------------------------------------------------
# Code stays in the git clone in $HOME; everything heavy lives on scratch (not backed up; files
# unread for 60 days are purged).
PC_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${PC_SCRATCH:=/scratch/$USER/preventing-collapse}"
: "${PC_ENV:=$PC_SCRATCH/env}"              # overlay.ext3, sif_path, build_info.txt
PC_OVERLAY=$PC_ENV/overlay.ext3
PC_LOGS=$PC_SCRATCH/logs                    # every job's log: <job name>-<job id>.out
PC_CACHE=$PC_SCRATCH/cache
# Extra host paths to make visible in the container, comma-separated (e.g. a shared copy of the
# dataset outside /scratch/$USER). /scratch/$USER and $HOME are always visible.
: "${PC_BIND:=}"
export PC_REPO PC_SCRATCH PC_ENV PC_OVERLAY PC_LOGS PC_CACHE PC_BIND PC_ACCOUNT PC_MAIL PC_MAIL_TYPE PC_GPU

# What the code reads (README "Local setup"). They take precedence over a .env in the clone.
# The dataset must be at $THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}/*.hdf5.
export THE_WELL_DATA_DIR=${THE_WELL_DATA_DIR:-$PC_SCRATCH/data/the_well}
export JEPA_OUT_PATH=${JEPA_OUT_PATH:-$PC_SCRATCH/checkpoints}      # run directories, last.pt
export JEPA_CACHE_PATH=${JEPA_CACHE_PATH:-$PC_SCRATCH/dataset_cache} # probe embedding caches

# Every cache on scratch: anything left at its default lands in ~/.cache and fills the 30,000-file
# home quota. wandb writes its run folders to $WANDB_DIR/wandb/ (default: the current directory).
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$PC_CACHE/xdg}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$PC_CACHE/uv}
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$PC_CACHE/apptainer}
export HF_HOME=${HF_HOME:-$PC_CACHE/huggingface}
export TORCH_HOME=${TORCH_HOME:-$PC_CACHE/torch}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PC_CACHE/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PC_CACHE/inductor}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PC_CACHE/matplotlib}
export WANDB_DIR=${WANDB_DIR:-$PC_SCRATCH}
export WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-$PC_CACHE/wandb}
export WANDB_DATA_DIR=${WANDB_DATA_DIR:-$PC_CACHE/wandb-data}
