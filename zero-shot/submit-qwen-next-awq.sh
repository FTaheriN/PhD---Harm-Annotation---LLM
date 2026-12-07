#!/usr/bin/env bash
set -euo pipefail
umask 077

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
project_dir="$(dirname -- "$script_dir")"

# Set paths here or export overrides before launching.
export HF_HOME="${HF_HOME:-$project_dir/hf-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export CLIENT_PYTHON="${CLIENT_PYTHON:-$script_dir/client-env/bin/python}"
export TASK_ID_FIELD="${TASK_ID_FIELD:-task_id}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
export SPAN_MODULES="${SPAN_MODULES-GCCcore/11.3.0 Apptainer/1.1.8 Python/3.10.4}"
RESULTS_ROOT="${RESULTS_ROOT:-/scratch/punim0478/fatitaheri/zero-shot-results}"
INSTRUCTION_PROMPT="${INSTRUCTION_PROMPT:-$script_dir/code/prompts/span_harm_category_prompt.txt}"
HARM_CATEGORIES="${HARM_CATEGORIES:-$script_dir/code/prompts/harm_categories_merged.txt}"

# A separate single-model run. Override the image or allocation if needed.
models=(
    "cyankiwi/Qwen3-Next-80B-A3B-Instruct-AWQ-4bit|${AWQ_IMAGE:-$script_dir/vllm-0.25.1.sif}|${AWQ_GPUS:-1}|${AWQ_CONSTRAINT:-dlg5}"
)
export SPAN_THINKING=0
export SPAN_MAX_TOKENS="${SPAN_MAX_TOKENS:-2048}"
if [[ ! "$SPAN_MAX_TOKENS" =~ ^[1-9][0-9]*$ || ! "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] ||
   (( SPAN_MAX_TOKENS >= MAX_MODEL_LEN )); then
    echo "SPAN_MAX_TOKENS must be a positive integer below MAX_MODEL_LEN." >&2
    exit 2
fi

dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi
if (( $# < 1 )); then
    echo "Usage: bash $0 [--dry-run] DATASET [sbatch options...]" >&2
    exit 2
fi
dataset="$(realpath -e -- "$1")"
instruction="$(realpath -e -- "$INSTRUCTION_PROMPT")"
categories="$(realpath -e -- "$HARM_CATEGORIES")"
shift
printf 'Thinking: %s | Max generation tokens: %s\n' "$SPAN_THINKING" "$SPAN_MAX_TOKENS"

for index in "${!models[@]}"; do
    IFS='|' read -r model image gpus constraint <<< "${models[index]}"
    image="$(realpath -e -- "$image")"
    if [[ ! -f "$image" || ! -r "$image" || ! -s "$image" || ! "$gpus" =~ ^[1-9][0-9]*$ ]]; then
        echo "Expected a readable SIF and positive GPU count for $model: $image" >&2
        exit 2
    fi
    models[index]="$model|$image|$gpus${constraint:+|$constraint}"
    printf 'Model: %s | Image: %s | GPUs: %s | Constraint: %s\n' \
        "$model" "$image" "$gpus" "${constraint:-default}"
done

# Check prompt, input IDs and client imports before submitting any job.
bash "$script_dir/qwen-next-awq-inference.sbatch" --dry-run \
    "$script_dir" "$dataset" "$instruction" "$categories"
if [[ "$dry_run" == true ]]; then
    echo "Dry run passed. No Slurm jobs submitted."
    exit 0
fi

mkdir -p -- "$RESULTS_ROOT"
batch_dir="$(mktemp -d -- "$(realpath -e -- "$RESULTS_ROOT")/$(basename "${instruction%.*}")-XXXXXX")"
cp -- "$instruction" "$batch_dir/span_harm_category_prompt.txt"
cp -- "$categories" "$batch_dir/harm_categories.txt"
cp -- "${BASH_SOURCE[0]}" "$script_dir/qwen-next-awq-inference.sbatch" "$batch_dir/"
printf '%s\n' "${models[@]}" > "$batch_dir/models.txt"
echo "Results: $batch_dir"

for spec in "${models[@]}"; do
    IFS='|' read -r model image gpus constraint <<< "$spec"
    name="${model##*/}"
    constraint_arg=()
    if [[ -n "$constraint" ]]; then
        constraint_arg=(--constraint="$constraint")
    fi
    sbatch "${constraint_arg[@]}" --job-name="$name" --gres="gpu:$gpus" \
        --output="$batch_dir/%x-%j.slurm.log" "$@" \
        "$batch_dir/qwen-next-awq-inference.sbatch" \
        "$script_dir" "$dataset" "$batch_dir" "$model" "$image" "$gpus"
done
