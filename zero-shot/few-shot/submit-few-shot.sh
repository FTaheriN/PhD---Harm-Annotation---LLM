#!/usr/bin/env bash
set -euo pipefail
umask 077

few_shot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
zero_shot_dir="$(dirname -- "$few_shot_dir")"
project_dir="$(dirname -- "$zero_shot_dir")"

# Edit or export overrides. Keep the same prompt, decoding settings, and
# context limit for the zero-shot baseline if comparing it to this run.
# Model ID | SIF image | GPU count / tensor parallel size | Slurm constraint
models=(
    "Qwen/Qwen3.5-27B|${QWEN_IMAGE:-$zero_shot_dir/vllm-0.17.1.sif}|1|dlg5"
    # "google/gemma-4-26B-A4B-it|${GEMMA_IMAGE:-$zero_shot_dir/vllm-0.25.1.sif}|1|dlg5"
)
RESULTS_ROOT="${RESULTS_ROOT:-/scratch/punim0478/fatitaheri/few-shot-results}"
INSTRUCTION_PROMPT="${INSTRUCTION_PROMPT:-$zero_shot_dir/code/prompts/span_harm_category_prompt.txt}"
HARM_CATEGORIES="${HARM_CATEGORIES:-$zero_shot_dir/code/prompts/harm_categories_merged.txt}"
export HF_HOME="${HF_HOME:-$project_dir/hf-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export CLIENT_PYTHON="${CLIENT_PYTHON:-$zero_shot_dir/client-env/bin/python}"
export SPAN_MODULES="${SPAN_MODULES-GCCcore/11.3.0 Apptainer/1.1.8 Python/3.10.4}"
export TASK_ID_FIELD="${TASK_ID_FIELD:-task_id}"
export FEW_SHOT_SEED="${FEW_SHOT_SEED:-42}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
export SPAN_MAX_TOKENS="${SPAN_MAX_TOKENS:-2048}"
export SPAN_THINKING=0

dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi
if (( $# < 2 )); then
    echo "Usage: bash $0 [--dry-run] DATASET EXAMPLES [sbatch options...]" >&2
    exit 2
fi
dataset="$(realpath -e -- "$1")"
examples="$(realpath -e -- "$2")"
case "${examples,,}" in
    *.jsonl) examples_name=examples.jsonl ;;
    *.json) examples_name=examples.json ;;
    *) echo "EXAMPLES must be a .json or .jsonl file." >&2; exit 2 ;;
esac
shift 2

instruction="$(realpath -e -- "$INSTRUCTION_PROMPT")"
categories="$(realpath -e -- "$HARM_CATEGORIES")"
for index in "${!models[@]}"; do
    IFS='|' read -r model image gpus constraint <<< "${models[index]}"
    image="$(realpath -e -- "$image")"
    if [[ ! -f "$image" || ! -r "$image" || ! -s "$image" || ! "$gpus" =~ ^[1-9][0-9]*$ ]]; then
        echo "Expected a readable SIF and a positive GPU count for $model: $image" >&2
        exit 2
    fi
    models[index]="$model|$image|$gpus|$constraint"
    printf 'Model: %s | Image: %s | GPUs: %s | Constraint: %s\n' \
        "$model" "$image" "$gpus" "$constraint"
done
if [[ ! "$SPAN_MAX_TOKENS" =~ ^[1-9][0-9]*$ || ! "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] ||
   (( SPAN_MAX_TOKENS >= MAX_MODEL_LEN )); then
    echo "SPAN_MAX_TOKENS must be a positive integer below MAX_MODEL_LEN." >&2
    exit 2
fi

stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/code/prompts"
cp -- "$zero_shot_dir/code/"{classify_llm,ingest}.py "$stage/code/"
cp -- "$zero_shot_dir/code/prompts/system_prompt.txt" "$stage/code/prompts/"
cp -- "$few_shot_dir/few_shot.py" "$stage/code/pipeline.py"
cp -- "$few_shot_dir/submit-few-shot.sh" "$zero_shot_dir/span-inference.sbatch" "$stage/"
cp -- "$examples" "$stage/$examples_name"
cp -- "$instruction" "$stage/span_harm_category_prompt.txt"
cp -- "$categories" "$stage/harm_categories.txt"
export FEW_SHOT_FILE="$stage/$examples_name"

bash "$stage/span-inference.sbatch" --dry-run "$stage" "$dataset" \
    "$stage/span_harm_category_prompt.txt" "$stage/harm_categories.txt"
if [[ "$dry_run" == true ]]; then
    echo "Dry run passed. No Slurm jobs submitted."
    exit 0
fi

mkdir -p -- "$RESULTS_ROOT"
batch_dir="$(mktemp -d -- "$(realpath -e -- "$RESULTS_ROOT")/few-shot-XXXXXX")"
cp -R -- "$stage/." "$batch_dir/"
export FEW_SHOT_FILE="$batch_dir/$examples_name"
printf 'examples=%s\nseed=%s\n' "$examples" "$FEW_SHOT_SEED" > "$batch_dir/few-shot-settings.txt"
echo "Results: $batch_dir"
printf '%s\n' "${models[@]}" > "$batch_dir/models.txt"
for spec in "${models[@]}"; do
    IFS='|' read -r model image gpus constraint <<< "$spec"
    constraint_arg=()
    if [[ -n "$constraint" ]]; then
        constraint_arg=(--constraint="$constraint")
    fi
    sbatch --job-name="${model##*/}-few-shot" --gres="gpu:$gpus" "$@" \
        "${constraint_arg[@]}" --output="$batch_dir/%x-%j.slurm.log" \
        "$batch_dir/span-inference.sbatch" "$batch_dir" "$dataset" "$batch_dir" "$model" "$image" "$gpus"
done
