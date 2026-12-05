#!/bin/bash
#SBATCH --job-name=vicreg-full
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/af5338/dl_project/logs/vicreg_full_%j.out
#SBATCH --error=/scratch/af5338/dl_project/logs/vicreg_full_%j.err

set -eo pipefail

export PROJECT="/scratch/af5338/dl_project"
export THE_WELL_DATA_DIR="$PROJECT/data"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline

IMAGE="/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif"
OVERLAY="$PROJECT/env/dl_project.ext3"

cd "$PROJECT/physical-representation-learning"

mkdir -p "$PROJECT/checkpoints/vicreg_full"

echo "=== JOB INFORMATION ==="
echo "Job ID: $SLURM_JOB_ID"
hostname
date

echo "=== SOURCE REVISION ==="
git rev-parse HEAD

echo "=== GPU INFORMATION ==="
nvidia-smi

echo "=== STARTING VICREG BASELINE ==="

singularity exec --nv \
    --overlay "$OVERLAY":ro \
    "$IMAGE" /bin/bash -c '
set -e
source /ext3/env.sh

python -m physics_jepa.train_jepa \
    configs/train_activematter_fall26.yaml \
    +train.save_every_steps=256 \
    train.run_name=vicreg-full \
    out_path="$PROJECT/checkpoints/vicreg_full"
'

echo "=== TRAINING COMPLETE ==="
date
