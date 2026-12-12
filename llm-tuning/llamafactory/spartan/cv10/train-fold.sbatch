#!/usr/bin/env bash
#SBATCH --job-name=annotation-cv10
#SBATCH --account=punim0478
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --constraint=dlg6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=07:00:00

set -euo pipefail
umask 077

export HF_HOME="${HF_HOME:-$(dirname -- "$2")/hf-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
nvidia-smi
exec "$1" "$2/cv10.py" train "$2" "$SLURM_ARRAY_TASK_ID" "$SLURM_JOB_ID"
