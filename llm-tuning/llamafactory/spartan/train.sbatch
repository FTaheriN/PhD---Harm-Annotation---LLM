#!/usr/bin/env bash
#SBATCH --account=punim0478
#SBATCH --constraint=dlg5
#SBATCH --job-name=annotation-sft
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00

set -euo pipefail
umask 077

if (( $# != 4 )); then
    echo "Submit this job with spartan/submit.sh." >&2
    exit 2
fi

export HF_HOME="${HF_HOME:-$4/hf-cache}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
nvidia-smi
exec "$1" "$2" "$3" "$4"
