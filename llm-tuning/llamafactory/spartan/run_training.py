"""Run the Colab tuning pipeline on a single Spartan GPU."""

import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from annotation_pipeline import run_pipeline
from prepare_dataset import check_model_lengths, prepare_from_config

SPLITS = ("train", "validation", "test")


def prepare_or_reuse(config_path, config, root):
    preparation = config["preparation"]
    context = preparation.get("include_thread_context", False)
    if type(context) is not bool:
        raise ValueError("preparation.include_thread_context must be true or false.")

    instruction = config_path.parent / Path(preparation["instruction_path"]).expanduser()
    categories = config_path.parent / Path(preparation["categories_path"]).expanduser()
    gold = config["evaluation"]["gold_paths"]
    sources = [instruction, categories] + [
        config_path.parent / Path(gold[split]).expanduser() for split in SPLITS
    ]
    fingerprints = {}
    for source in sources:
        with source.open("rb") as file:
            fingerprints[str(source.resolve())] = hashlib.file_digest(file, "sha256").hexdigest()
    manifest = {"files": fingerprints, "include_thread_context": context}

    root.mkdir(parents=True, exist_ok=True)
    dataset = root / f"{instruction.stem}--{categories.stem}"
    required = ["dataset_info.json", *(f"{split}.json" for split in SPLITS)]
    with dataset.with_suffix(dataset.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        metadata = dataset / "spartan-preparation.json"
        if dataset.exists():
            if not metadata.is_file() or any(not (dataset / name).is_file() for name in required):
                raise ValueError(f"Existing dataset is incomplete or untracked: {dataset}")
            if json.loads(metadata.read_text(encoding="utf-8")) != manifest:
                raise ValueError(f"Inputs changed for {dataset}. Archive it or use a different results root.")
            print(f"Reusing prepared dataset: {dataset}", flush=True)
            return dataset

        with TemporaryDirectory(dir=root) as stage:
            prepared = prepare_from_config(config_path, Path(stage) / "dataset")
            (prepared / metadata.name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            prepared.rename(dataset)

    print(f"Prepared dataset: {dataset}", flush=True)
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("results_root", type=Path)
    args = parser.parse_args()

    config_path = args.config.resolve()
    root = args.results_root.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    training = config["training"]
    options = config.get("spartan", {})
    if isinstance(training.get("quantization_bit"), str):
        raise ValueError("training.quantization_bit must be YAML null or an integer such as 4.")

    dataset = prepare_or_reuse(config_path, config, root / "prepared-data")
    cutoff = training.get("cutoff_len", 2048)
    if options.get("check_lengths", True):
        check_model_lengths(
            dataset, training["model_name_or_path"], training["template"], cutoff,
            revision=training.get("model_revision", "main"),
        )

    steps = training.get("max_steps", -1)
    mode = f"steps{steps}" if steps > 0 else f"epochs{training.get('num_train_epochs', 2)}"
    group = f"lr{training.get('learning_rate', 1e-4):g}-ctx{cutoff}-{mode}"
    result = run_pipeline(
        config_path, dataset, root / "runs" / dataset.name / group,
        epoch_splits=("train", "validation"),
        epoch_limit=options.get("epoch_limit"),
        final_limit=options.get("final_limit"),
        max_new_tokens=options.get("max_new_tokens", 1024),
        live_plot=False,
    )
    print(f"Completed run: {result['run_dir']}", flush=True)


if __name__ == "__main__":
    main()
