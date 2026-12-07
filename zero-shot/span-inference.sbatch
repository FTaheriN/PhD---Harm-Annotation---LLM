#!/bin/bash -l
#SBATCH --job-name=span-model
#SBATCH --account=punim0478
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
umask 077

if [[ -n "${SPAN_MODULES:-}" ]]; then
    read -r -a modules <<< "$SPAN_MODULES"
    module load "${modules[@]}"
fi

run_client() {
    local prompts=$1
    shift
    PYTHONPATH="$code_dir${PYTHONPATH:+:$PYTHONPATH}" VLLM_MODERN_SPAN_API=1 \
        "$CLIENT_PYTHON" - "$prompts" --span-annotations \
        --task-id-field "$TASK_ID_FIELD" --data-dir "$dataset" "$@" <<'PY'
import sys
from pathlib import Path

import pipeline

pipeline.PROMPTS_DIR = Path(sys.argv.pop(1))
template = (pipeline.PROMPTS_DIR / "span_harm_category_prompt.txt").read_text(encoding="utf-8")
if "{thread_title}" in template or "{preceding_post}" in template:
    raise ValueError("The zero-shot client expects a post-only prompt with {categories} and {text}.")
pipeline.main()
PY
}

if [[ "${1:-}" == --dry-run ]]; then
    code_dir="$2/code"
    dataset="$3"
    prompts="$(mktemp -d)"
    trap 'rm -rf -- "$prompts"' EXIT
    cp -- "$4" "$prompts/span_harm_category_prompt.txt"
    cp -- "$5" "$prompts/harm_categories.txt"
    if [[ -n "${6:-}" ]]; then
        "$CLIENT_PYTHON" "$code_dir/retry_span_lengths.py" prepare "$6" "$dataset" \
            "$TASK_ID_FIELD" "$prompts/retry-input.json" --mode "${7:-length}"
        dataset="$prompts/retry-input.json"
    fi
    run_client "$prompts" --dry-run
    exit 0
fi

code_dir="$1/code"
dataset="$2"
batch_dir="$3"
model="$4"
image="$5"
gpus="$6"
retry_path="${7:-}"
retry_mode="${8:-length}"
dtype=bfloat16
name="${model##*/}"
reasoning_parser=()
if [[ "${SPAN_THINKING:-0}" == 1 ]]; then
    case "$model" in
        Qwen/Qwen3*) reasoning_parser=(--reasoning-parser qwen3) ;;
        google/gemma-4-*) reasoning_parser=(--reasoning-parser gemma4) ;;
        *) echo "No reasoning parser configured for $model." >&2; exit 2 ;;
    esac
fi
run_dir="$batch_dir/$name-$SLURM_JOB_ID"
mkdir -- "$run_dir"
if [[ -n "$retry_path" ]]; then
    dtype="${SPAN_RETRY_DTYPE:-bfloat16}"
    "$CLIENT_PYTHON" "$code_dir/retry_span_lengths.py" prepare "$retry_path" "$dataset" \
        "$TASK_ID_FIELD" "$run_dir/retry-input.json" --mode "$retry_mode"
fi
mkdir -p -- "$HF_HOME" "$HF_HUB_CACHE"

port=$((20000 + SLURM_JOB_ID % 30000))
server_url="http://127.0.0.1:$port"
printf 'model=%s\nimage=%s\ntensor_parallel_size=%s\ndataset=%s\nprompt=%s\ncategories=%s\ntask_id_field=%s\nmax_model_len=%s\n' \
    "$model" "$image" "$gpus" "$dataset" "$batch_dir/span_harm_category_prompt.txt" \
    "$batch_dir/harm_categories.txt" "$TASK_ID_FIELD" "$MAX_MODEL_LEN" > "$run_dir/settings.txt"

printf 'thinking=%s\nmax_generation_tokens=%s\nreasoning_parser=%s\n' \
    "${SPAN_THINKING:-0}" "${SPAN_MAX_TOKENS:-2048}" "${reasoning_parser[1]:-}" >> "$run_dir/settings.txt"

if [[ -n "$retry_path" ]]; then
    printf 'retry_source=%s\nretry_mode=%s\ndtype=%s\n' "$retry_path" "$retry_mode" "$dtype" >> "$run_dir/settings.txt"
    dataset="$run_dir/retry-input.json"
fi

nvidia-smi
apptainer run --nv \
    --bind "$HF_HOME:$HF_HOME" --bind "$HF_HUB_CACHE:$HF_HUB_CACHE" \
    --env "HF_HOME=$HF_HOME" --env "HF_HUB_CACHE=$HF_HUB_CACHE" \
    "$image" --model "$model" --served-model-name "$name" \
    --tensor-parallel-size "$gpus" --dtype "$dtype" --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs 2 --gpu-memory-utilization 0.90 \
    --host 127.0.0.1 --port "$port" "${reasoning_parser[@]}" > "$run_dir/vllm.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

SECONDS=0
until curl --fail --silent --max-time 5 "$server_url/health" >/dev/null; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= 1800 )); then
        echo "vLLM did not become ready. See $run_dir/vllm.log." >&2
        exit 1
    fi
    sleep 5
done

run_client "$batch_dir" --vllm-url "$server_url/v1" --model "$name" --thinking-budget 0 \
    --output "$run_dir/predictions.jsonl" --log-file "$run_dir/pipeline.log"
echo "Predictions: $run_dir/predictions.jsonl"

if [[ -n "$retry_path" ]]; then
    "$CLIENT_PYTHON" "$code_dir/retry_span_lengths.py" merge "$retry_path" "$run_dir/predictions.jsonl" --mode "$retry_mode"
fi


# cd /scratch/punim0478/fatitaheri/llm-serving

# DATASET=/data/gpfs/projects/punim0478/fatitaheri/annotations/data/harm_consensus_5_piiRev_filtered/harm_consensus_mapped_filtered.json

# export HARM_CATEGORIES="$PWD/zero-shot/code/prompts/harm_categories_merged.txt"

# bash zero-shot/submit-three-span-models.sh --dry-run "$DATASET"

# PREDICTIONS=/scratch/punim0478/fatitaheri/zero-shot-results/span_harm_category_prompt-27TkRT/Qwen3.5-27B-36208775
# SPAN_MAX_TOKENS=6144 MAX_MODEL_LEN=12288 \
#   bash zero-shot/submit-three-span-models.sh \
#   --dry-run --retry-length "$PREDICTIONS"