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

# Change these three rows to select the models, images and GPU counts.
# Format: Hugging Face model ID | SIF path | tensor parallel size
# Format: model ID | SIF path | GPU count | constraint
# models=(
#     "Qwen/Qwen3.5-27B|${QWEN_IMAGE:-$script_dir/vllm-0.17.1.sif}|1|dlg5"
#     "Qwen/Qwen3-30B-A3B-Instruct-2507|${QWEN_IMAGE:-$script_dir/vllm-0.17.1.sif}|1|dlg5"
#     "Qwen/Qwen3.5-35B-A3B|${QWEN_IMAGE:-$script_dir/vllm-0.17.1.sif}|1|dlg5"
#     "google/gemma-4-12B-it|${GEMMA_IMAGE:-$script_dir/vllm-0.25.1.sif}|1|dlg4"
#     "google/gemma-4-26B-A4B-it|${GEMMA_IMAGE:-$script_dir/vllm-0.25.1.sif}|1|dlg5"
#     "google/gemma-4-31B-it|${GEMMA_IMAGE:-$script_dir/vllm-0.25.1.sif}|1|dlg5"
# )
models=(
    "Qwen/Qwen3.5-2B|${QWEN_IMAGE:-$script_dir/vllm-0.17.1.sif}|1|dlg4"
    "Qwen/Qwen3.5-9B|${QWEN_IMAGE:-$script_dir/vllm-0.17.1.sif}|1|dlg4"
    "google/gemma-4-E2B-it|${GEMMA_IMAGE:-$script_dir/vllm-0.25.1.sif}|1|dlg4"
)

# Set SPAN_THINKING=1 for the separate reasoning comparison.
export SPAN_THINKING="${SPAN_THINKING:-0}"
case "$SPAN_THINKING" in
    0) default_max_tokens=2048 ;;
    1)
        default_max_tokens=4096
        models=(
            "Qwen/Qwen3.5-27B|${QWEN_IMAGE:-$script_dir/vllm-0.17.1.sif}|1|dlg5"
            "google/gemma-4-31B-it|${GEMMA_IMAGE:-$script_dir/vllm-0.25.1.sif}|1|dlg5"
            "google/gemma-4-12B-it|${GEMMA_IMAGE:-$script_dir/vllm-0.25.1.sif}|1|dlg4"
            "google/gemma-4-26B-A4B-it|${GEMMA_IMAGE:-$script_dir/vllm-0.25.1.sif}|1|dlg5"
            "Qwen/Qwen3-30B-A3B-Thinking-2507|${QWEN_IMAGE:-$script_dir/vllm-0.17.1.sif}|1|dlg5"
            "Qwen/Qwen3.5-9B|${QWEN_IMAGE:-$script_dir/vllm-0.17.1.sif}|1|dlg4"
        )
        ;;
    *) echo "SPAN_THINKING must be 0 or 1." >&2; exit 2 ;;
esac
export SPAN_MAX_TOKENS="${SPAN_MAX_TOKENS:-$default_max_tokens}"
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

for index in "${!models[@]}"; do
    IFS='|' read -r model image gpus constraint <<< "${models[index]}"
    image="$(realpath -e -- "$image")"
    if [[ ! -f "$image" || ! -r "$image" || ! -s "$image" || ! "$gpus" =~ ^[1-9][0-9]*$ ]]; then
        echo "Expected a readable SIF and positive GPU count for $model: $image" >&2
        exit 2
    fi
    models[index]="$model|$image|$gpus|$constraint"
    printf 'Model: %s | Image: %s | GPUs: %s | Constraint: %s\n' "$model" "$image" "$gpus" "$constraint"
done

# Check prompt, input IDs and client imports before submitting any job.
bash "$script_dir/span-inference.sbatch" --dry-run \
    "$script_dir" "$dataset" "$instruction" "$categories"
if [[ "$dry_run" == true ]]; then
    echo "Dry run passed. No Slurm jobs submitted."
    exit 0
fi

mkdir -p -- "$RESULTS_ROOT"
batch_dir="$(mktemp -d -- "$(realpath -e -- "$RESULTS_ROOT")/$(basename "${instruction%.*}")-XXXXXX")"
cp -- "$instruction" "$batch_dir/span_harm_category_prompt.txt"
cp -- "$categories" "$batch_dir/harm_categories.txt"
cp -- "${BASH_SOURCE[0]}" "$script_dir/span-inference.sbatch" "$batch_dir/"
printf '%s\n' "${models[@]}" > "$batch_dir/models.txt"
echo "Results: $batch_dir"

for spec in "${models[@]}"; do
    IFS='|' read -r model image gpus constraint <<< "$spec"
    name="${model##*/}"
    sbatch --job-name="$name" --gres="gpu:$gpus" "$@" \
        --constraint="$constraint" \
        --output="$batch_dir/%x-%j.slurm.log" \
        --error="$batch_dir/%x-%j.slurm.err" \
        "$batch_dir/span-inference.sbatch" \
        "$script_dir" "$dataset" "$batch_dir" "$model" "$image" "$gpus"
done
