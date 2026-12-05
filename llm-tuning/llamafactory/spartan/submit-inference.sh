#!/usr/bin/env bash
set -euo pipefail
umask 077

# Edit these defaults for your Spartan allocation, or export overrides.
export LF_ROOT="${LF_ROOT:-/scratch/punim0478/fatitaheri/llm-serving/llm-tuning/llamafactory}"
export HF_HOME="${HF_HOME:-/scratch/punim0478/fatitaheri/llm-serving/hf-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
SPARTAN_ACCOUNT="${SPARTAN_ACCOUNT:-punim0478}"

if (( $# < 1 )); then
    echo "Usage: bash submit-inference.sh COMPLETED_RUN_DIR [sbatch options...]" >&2
    exit 2
fi

module load GCCcore/11.3.0 Python/3.11.3

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
pipeline="$(realpath -e -- "$script_dir/../code/annotation_pipeline.py")"
python="$(realpath -e -- "$LF_ROOT")/venv/bin/python"
run_dir="$(realpath -e -- "$1")"
shift

if [[ ! -x "$python" ]]; then
    echo "Virtual environment Python not found at $python." >&2
    exit 2
fi
dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=true
    shift
fi
output_dir="$("$python" - "$run_dir" "$dry_run" <<'PY'
import json
import sys
from pathlib import Path
from tempfile import mkdtemp

run_dir = Path(sys.argv[1])
config = json.loads((run_dir / "train.json").read_text(encoding="utf-8"))
options = json.loads((run_dir / "pipeline-options.json").read_text(encoding="utf-8"))
adapter = Path(config["output_dir"]).expanduser()
if not adapter.is_absolute():
    adapter = run_dir / adapter
adapter = adapter.resolve()
config["output_dir"] = str(adapter)
if not (adapter / "adapter_config.json").is_file():
    raise FileNotFoundError(f"Saved adapter configuration missing in {adapter}")

options["final_limit"] = None
if sys.argv[2] == "true":
    if not any(
        (adapter / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError(f"Saved adapter weights missing in {adapter}")

    splits = ("train", "validation", "test")
    data_dir = Path(config["dataset_dir"])
    gold_paths = options["gold_paths"]
    if set(gold_paths) != set(splits):
        raise ValueError("gold_paths must contain train, validation, and test.")

    print(f"Model: {config['model_name_or_path']}")
    print(f"Template: {config['template']}")
    print(f"Adapter: {adapter}")

    for split in splits:
        prepared = data_dir / f"{split}.json"
        gold = Path(gold_paths[split])
        for path in (prepared, gold):
            if not path.is_file():
                raise FileNotFoundError(path)
        print(f"{split}: prepared={prepared} | gold={gold}")

    print("Dry run passed. Full inference will use final_limit=null.")
    sys.exit(0)
output_dir = Path(mkdtemp(prefix="full-inference-", dir=run_dir))
for name, settings in (("train.json", config), ("pipeline-options.json", options)):
    (output_dir / name).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
print(output_dir)
PY
)"
if [[ "$dry_run" == true ]]; then
    printf '%s\n' "$output_dir"
    exit 0
fi

echo "Inference results: $output_dir"
exec sbatch --account="$SPARTAN_ACCOUNT" "$@" --output="$output_dir/inference-%j.log" \
    "$script_dir/inference.sbatch" "$python" "$pipeline" "$output_dir"


# /scratch/punim0478/fatitaheri/tuning-results/runs/span-annot--harm_categories_merged/lr0.0001-ctx2048-epochs4/Qwen3-30B-A3B-Instruct-2507-r8-20261204T182126753117Z/train.json