#!/bin/bash
# Look at the cluster before the first build: read-only, a few seconds. Run it where you submit jobs
# from (an Open OnDemand / Jupyter terminal, or a login node) and paste the output back.
#
#   hpc/check_cluster.sh
#
# Shows the partitions and their limits, the account and its GPU-hour use, the container runtime and
# images, scratch, network access (from this node) and the settings hpc/config.sh resolves to.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

section() { printf '\n== %s\n' "$*"; }
show() { echo "\$ $*"; "$@" 2>&1 | head -n 40; }

section "this node and the settings in hpc/config.sh"
echo "host $(hostname), user $USER, inside job ${SLURM_JOB_ID:-none} (partition ${SLURM_JOB_PARTITION:-?})"
echo "clone $PC_REPO: branch $(git -C "$PC_REPO" rev-parse --abbrev-ref HEAD 2>/dev/null), commit $(git -C "$PC_REPO" rev-parse --short HEAD 2>/dev/null)"
echo "account       $PC_ACCOUNT"
echo "GPU jobs      $PC_SBATCH_GPU"
echo "CPU jobs      $PC_SBATCH_CPU"
echo "interactive   $PC_SBATCH_INTERACTIVE"
echo "scratch       $PC_SCRATCH"
echo "data          $THE_WELL_DATA_DIR/active_matter/data"

section "partitions: name, state, time limit, nodes, CPUs, memory (MB), GPUs"
show sinfo -o "%16P %6a %12l %6D %5c %9m %24G"

section "account associations and limits"
show sacctmgr -n -P show associations where user="$USER" format=Account,Partition,GrpTRESMins,MaxWall,QOS
section "use of $PC_ACCOUNT (GrpTRESRaw = TRES-minutes used, against GrpTRESMins)"
show sshare -A "$PC_ACCOUNT" -u "$USER" -o "Account%24,User%10,GrpTRESMins%40,GrpTRESRaw%80"

section "container runtime"
echo "runtime: $PC_APPTAINER"
show "$PC_APPTAINER" --version
section "images in /share/apps/images (the build uses: $(pc_find_sif || true))"
show ls /share/apps/images/
section "overlay templates (the build uses: $PC_OVERLAY_TEMPLATE)"
show ls /share/apps/overlay-fs-ext3/
[[ -f $PC_OVERLAY_TEMPLATE ]] && echo "template found" || echo "TEMPLATE MISSING: $PC_OVERLAY_TEMPLATE"

section "storage"
show ls -ld "/scratch/$USER" "$PC_SCRATCH"
show df -h "$HOME" "/scratch/$USER"
command -v myquota >/dev/null && show myquota
[[ -f $PC_ENV/build_info.txt ]] && { echo "existing environment:"; cat "$PC_ENV/build_info.txt"; }

section "network from this node (HTTP status: any number but 000 means reachable)"
for url in https://pypi.org/simple/ https://files.pythonhosted.org https://github.com https://astral.sh \
           https://huggingface.co https://api.wandb.ai; do
    printf '%-32s %s\n' "$url" "$(curl -sS -o /dev/null --max-time 10 -w '%{http_code}' "$url" 2>&1 | tail -c 80)"
done

section "tools on this node"
for t in sbatch srun sacct git tmux curl gunzip nvidia-smi; do
    printf '%-12s %s\n' "$t" "$(command -v "$t" || echo '-')"
done
