#!/usr/bin/env bash
set -euo pipefail
umask 077

if (( $# < 2 )); then
    echo "Usage: bash submit.sh CONFIG.yaml RESULTS_ROOT [sbatch options...]" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
config="$(realpath -e -- "$1")"
mkdir -p -- "$2"
results="$(realpath -e -- "$2")"
shift 2

: "${LF_ROOT:?Set LF_ROOT to the directory containing your Spartan LLaMA-Factory venv}"
python="$(realpath -e -- "$LF_ROOT")/venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "LLaMA-Factory environment not found at $python. See spartan/README.md." >&2
    exit 2
fi

mkdir -p -- "$results/slurm"
exec sbatch "$@" --output="$results/slurm/%x-%j.log"     "$script_dir/train.sbatch" "$python" "$script_dir/run_training.py" "$config" "$results"
