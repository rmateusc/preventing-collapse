# Settings and paths for running this repository on an NYU HPC Slurm cluster. Sourced by every hpc/
# script, where you submit from and again inside the container, so jobs and interactive shells see the
# same values.
#
# A value already in the environment wins over the default below: change one for a single command
# (`PC_SCRATCH=/scratch/$USER/other hpc/submit_train.sh ...`) or for good in ~/.bashrc on the cluster.
# The defaults are for NYU HPC Cloud Bursting (Open OnDemand: https://ood.burst.hpc.nyu.edu), which the
# course (DS-GA 1008, Fall 2026) requires for coursework. Values for the Torch cluster: hpc/README.md.

# --- cluster -----------------------------------------------------------------------------------
# Slurm account: the course's, the same for every student (`sacctmgr show associations where user=$USER`).
# Every job must name it; without one Slurm falls back to the invalid account "users".
: "${PC_ACCOUNT:=${SBATCH_ACCOUNT:-ds_ga_1008_002-2026fa}}"
# sbatch options of the three kinds of job. Cloud Bursting needs the partition named:
#   c12m85-a100-1   1 x A100 40 GB, 12 CPUs, 85 GB    (GPU jobs; c24m170-a100-2 has 2 GPUs: this code uses 1)
#   n2c48m24        24 CPUs, 23.5 GB, no GPU          (environment build, download, analysis)
#   interactive     2 CPUs, 1.5 GB                    (small interactive jobs)
# (sinfo, 2026-12-05: no partition time limit; the limit is the 300 GPU hours per student.)
# GPU instances whose GPU utilization stays low for 20 minutes are shut down: never CPU work on a GPU node.
: "${PC_SBATCH_GPU:=--partition=c12m85-a100-1 --gres=gpu:1}"
: "${PC_SBATCH_CPU:=--partition=n2c48m24}"
: "${PC_SBATCH_INTERACTIVE:=--partition=interactive}"
# Job e-mails. PC_MAIL= (set, but empty): no e-mails. (Not named MAIL: bash uses that for the local mail spool.)
: "${PC_MAIL=$USER@nyu.edu}"
: "${PC_MAIL_TYPE:=BEGIN,END,FAIL}"

# --- container ---------------------------------------------------------------------------------
# Apptainer, or singularity (its older name) where that is what the nodes have.
: "${PC_APPTAINER:=$(command -v apptainer || command -v singularity || echo apptainer)}"
# Image the environment is built in. Empty: the first of PC_SIF_CANDIDATES that exists, else the newest
# Ubuntu 22 / 24 image in /share/apps/images (see pc_find_sif). The image only provides the OS (glibc,
# git for the run records, a C compiler for torch.compile): torch's PyPI wheel (2.15.0, CUDA 13.2 runtime)
# brings its own CUDA libraries and nothing here compiles CUDA code, so the image's CUDA version does not
# matter. The overlay remembers the image it was built in ($PC_ENV/sif_path); jobs use that one.
: "${PC_SIF:=}"
: "${PC_SIF_CANDIDATES:=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif}"
# Empty overlay to copy (one torch venv is ~7 GB; `ls /share/apps/overlay-fs-ext3` for other sizes).
: "${PC_OVERLAY_TEMPLATE:=/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz}"
# The uv release used to build the environment (the one that wrote uv.lock).
: "${PC_UV_VERSION:=0.13.8}"

# --- paths -------------------------------------------------------------------------------------
# Code stays in the git clone (normally in $HOME); everything heavy lives on scratch (not backed up,
# and may be purged: copy results you want to keep elsewhere).
PC_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${PC_SCRATCH:=/scratch/$USER/preventing-collapse}"
: "${PC_ENV:=$PC_SCRATCH/env}"              # overlay.ext3, sif_path, build_info.txt
PC_OVERLAY=$PC_ENV/overlay.ext3
PC_LOGS=$PC_SCRATCH/logs                    # every job's log: <job name>-<job id>.out
PC_CACHE=$PC_SCRATCH/cache
# Extra host paths to make visible in the container, comma-separated (e.g. a shared copy of the
# dataset elsewhere). $PC_SCRATCH, /scratch/$USER (if it exists), $HOME and the clone are always visible.
: "${PC_BIND:=}"
export PC_REPO PC_SCRATCH PC_ENV PC_OVERLAY PC_LOGS PC_CACHE PC_BIND PC_ACCOUNT PC_MAIL PC_MAIL_TYPE
export PC_SBATCH_GPU PC_SBATCH_CPU PC_SBATCH_INTERACTIVE PC_SIF PC_SIF_CANDIDATES
# (PC_APPTAINER is not exported: each node looks up its own, unless you export it yourself.)

# What the code reads (README "Local setup"). They take precedence over a .env in the clone.
# The dataset must be at $THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}/*.hdf5.
export THE_WELL_DATA_DIR=${THE_WELL_DATA_DIR:-$PC_SCRATCH/data/the_well}
export JEPA_OUT_PATH=${JEPA_OUT_PATH:-$PC_SCRATCH/checkpoints}      # run directories, last.pt
export JEPA_CACHE_PATH=${JEPA_CACHE_PATH:-$PC_SCRATCH/dataset_cache} # probe embedding caches

# Every cache on scratch: anything left at its default lands in ~/.cache and fills the small home
# quota. wandb writes its run folders to $WANDB_DIR/wandb/ (default: the current directory).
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

# The image to build the environment in (see PC_SIF above); prints nothing if none is found.
pc_find_sif() {
    if [[ -n ${PC_SIF:-} ]]; then echo "$PC_SIF"; return; fi
    local c
    for c in $PC_SIF_CANDIDATES; do [[ -f $c ]] && { echo "$c"; return; }; done
    ls -1 /share/apps/images/*ubuntu*2[24].*.sif 2>/dev/null | sort -V | tail -n 1
}

# Forget the Slurm job this shell runs in, before submitting a new one: an Open OnDemand / Jupyter
# terminal is itself a job, and its variables would otherwise leak into the new job (srun would even
# start a step of the Jupyter job instead of a new job). Cluster settings (SLURM_CONF ...) are kept.
pc_leave_job_env() {
    local v
    for v in $(compgen -e); do
        case $v in
            SLURM_CONF|SLURM_CLUSTERS|SLURM_TIME_FORMAT) ;;
            SLURM_*) unset "$v" ;;
        esac
    done
}
