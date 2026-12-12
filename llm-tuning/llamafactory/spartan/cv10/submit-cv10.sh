#!/usr/bin/env bash
set -euo pipefail
umask 077

if (( $# < 1 )); then
    echo "Usage: bash submit-cv10.sh EXPERIMENT_DIR [sbatch options...]" >&2
    exit 2
fi
experiment="$(realpath -e -- "$1")"
shift
: "${LF_ROOT:?Set LF_ROOT to the directory containing your Spartan LLaMA-Factory venv}"
python="$(realpath -e -- "$LF_ROOT")/venv/bin/python"
parallel="${CV_PARALLEL:-10}"
if [[ ! -x "$python" || ! -f "$experiment/cv-manifest.json" || ! "$parallel" =~ ^([1-9]|10)$ ]]; then
    echo "Expected a valid venv, prepared CV experiment, and CV_PARALLEL from 1 to 10." >&2
    exit 2
fi

mkdir -p -- "$experiment/slurm"
exec sbatch "$@" --array="1-10%$parallel" --output="$experiment/slurm/%A_%a.log" \
    "$experiment/train-fold.sbatch" "$python" "$experiment"
