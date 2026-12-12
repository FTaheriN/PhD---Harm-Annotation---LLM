#!/usr/bin/env bash
set -euo pipefail
umask 077

cv_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
llamafactory_dir="$(cd -- "$cv_dir/../.." && pwd -P)"

# Experiment settings. Edit these paths once before running the launcher.
DATASET="${CV_DATASET:-/data/gpfs/projects/punim0478/fatitaheri/annotations/data/harm_consensus_5_piiRev_filtered/harm_consensus_mapped_filtered.json}"
CONFIG="${CV_CONFIG:-/scratch/punim0478/fatitaheri/llm-serving/llm-tuning/llamafactory/training_configs/qwen27b-overlap-merged.yaml}"
RESULTS_ROOT="${CV_RESULTS_ROOT:-/scratch/punim0478/fatitaheri/tuning-results}"
INSTRUCTION_PROMPT="${CV_INSTRUCTION_PROMPT-$llamafactory_dir/prompts/span-annot.txt}"
CATEGORIES_PROMPT="${CV_CATEGORIES_PROMPT-$llamafactory_dir/prompts/harm_categories_merged.txt}"
FOLD_SEED="${CV_SEED:-42}"

# Python and the shared model cache used by all ten jobs.
export LF_ROOT="${LF_ROOT:-/scratch/punim0478/fatitaheri/llm-serving/llm-tuning/llamafactory}"
export HF_HOME="${HF_HOME:-/scratch/punim0478/fatitaheri/llm-serving/hf-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
PYTHON_MODULES="${CV_PYTHON_MODULES-GCCcore/11.3.0 Python/3.11.3}"

# Slurm settings. CV_PARALLEL caps the number of simultaneous array jobs.
export CV_PARALLEL="${CV_PARALLEL:-10}"
slurm_options=(
    --account=punim0478
    --partition=deeplearn
    --qos=gpgpudeeplearn
    --constraint=dlg5
    --time=07:00:00
    --cpus-per-task=8
    --mem=96G
)

mode="${1:-}"
if (( $# > 1 )) || [[ -n "$mode" && "$mode" != --prepare-only && "$mode" != --submit-only ]]; then
    echo "Usage: bash run-cv10.sh [--prepare-only | --submit-only]" >&2
    exit 2
fi

if [[ -n "$PYTHON_MODULES" ]]; then
    read -r -a modules <<< "$PYTHON_MODULES"
    module load "${modules[@]}"
fi
python="$LF_ROOT/venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Missing virtual environment Python: $python" >&2
    exit 2
fi

if [[ "$mode" == --submit-only ]]; then
    model="$("$python" - "$CONFIG" <<'PY'
import sys
from pathlib import Path

import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(Path(config["training"]["model_name_or_path"]).name)
PY
)"
    experiment="$RESULTS_ROOT/${model}_merged_cv10"
    if [[ ! -f "$experiment/cv-manifest.json" ]]; then
        echo "Prepared experiment missing: $experiment" >&2
        exit 2
    fi
else
    if [[ ! -f "$DATASET" || ! -r "$DATASET" ]]; then
        echo "Set DATASET in run-cv10.sh or CV_DATASET to a readable original JSON or JSONL file." >&2
        exit 2
    fi
    prepare_args=(--source "$DATASET" --seed "$FOLD_SEED")
    if [[ -n "$INSTRUCTION_PROMPT" ]]; then
        prepare_args+=(--instruction-prompt "$INSTRUCTION_PROMPT")
    fi
    if [[ -n "$CATEGORIES_PROMPT" ]]; then
        prepare_args+=(--categories-prompt "$CATEGORIES_PROMPT")
    fi
    experiment="$("$python" "$cv_dir/cv10.py" prepare "$CONFIG" "$RESULTS_ROOT" "${prepare_args[@]}")"
fi

echo "Experiment: $experiment"
"$python" "$cv_dir/cv10.py" check "$experiment"
if [[ "$mode" != --prepare-only ]]; then
    bash "$cv_dir/submit-cv10.sh" "$experiment" "${slurm_options[@]}"
fi
