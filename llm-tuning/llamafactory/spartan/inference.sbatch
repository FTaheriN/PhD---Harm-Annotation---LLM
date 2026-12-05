#!/usr/bin/env bash
#SBATCH --account=punim0478
#SBATCH --constraint=dlg5
#SBATCH --job-name=annotation-inference
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00

set -euo pipefail
umask 077

if (( $# != 3 )); then
    echo "Submit this job with spartan/submit-inference.sh." >&2
    exit 2
fi

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
module load GCCcore/11.3.0 Python/3.11.3
nvidia-smi
exec "$1" "$2" "$3/train.json" "$3/pipeline-options.json" predict
