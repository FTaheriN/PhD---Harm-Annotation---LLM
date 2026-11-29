"""Single-GPU Colab workflow for LLaMA-Factory v0.9.5.

Keep this file beside annotation_predictions.py and import from that directory.
Example:
    from annotation_pipeline import run_pipeline
    result = run_pipeline("training.example.yaml", PREPARED_DIR, PROJECT / "runs")

The YAML can contain a training section for LLaMA-Factory and an evaluation
section for the original gold files and LLMSpanEvaluator options. Relative gold
paths in the YAML resolve from the YAML's directory.
"""

import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from annotation_predictions import (
    SPLITS,
    load_chat_model,
    predict_rows,
    predict_test,
    read_split,
)
from standard_overlap_eval import LLMSpanEvaluator

_EVENT = "ANNOTATION_EPOCH_METRICS "
_DEFAULTS = {
    "stage": "sft", "do_train": True, "do_eval": True,
    "model_name_or_path": "meta-llama/Llama-3.2-3B-Instruct",
    "model_revision": "main", "template": "llama3", "cutoff_len": 2048,
    "finetuning_type": "lora", "lora_rank": 16, "lora_target": "all",
    "lora_dropout": 0.0, "bf16": True, "gradient_checkpointing": True,
    "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 8, "learning_rate": 1e-4,
    "lr_scheduler_type": "cosine", "warmup_ratio": 0.03,
    "num_train_epochs": 2, "max_steps": -1,
    "eval_strategy": "epoch", "save_strategy": "epoch",
    "load_best_model_at_end": True, "metric_for_best_model": "eval_loss",
    "greater_is_better": False, "save_total_limit": 2, "logging_steps": 1,
    "report_to": "none", "seed": 42,
}


def _settings(training_config, data_dir, results_dir):
    overrides = (
        yaml.safe_load(Path(training_config).read_text(encoding="utf-8"))
        if isinstance(training_config, (str, Path)) else dict(training_config)
    )
    if not isinstance(overrides, dict):
        raise ValueError("Training configuration must contain a mapping.")
    data_dir = Path(data_dir).resolve()
    registry = json.loads((data_dir / "dataset_info.json").read_text(encoding="utf-8"))
    for split in ("train", "validation"):
        if registry.get(f"annotation_{split}", {}).get("file_name") != f"{split}.json":
            raise ValueError(f"Register annotation_{split} with file_name {split}.json.")

    settings = {**_DEFAULTS, **overrides}
    settings.update(
        dataset_dir=str(data_dir), dataset="annotation_train",
        eval_dataset="annotation_validation",
    )
    if settings.get("lora_alpha") is None:
        settings["lora_alpha"] = 2 * settings["lora_rank"]
    if settings.get("quantization_bit") is not None:
        settings.setdefault("quantization_method", "bitsandbytes")
    else:
        settings.pop("quantization_bit", None)
        settings.pop("quantization_method", None)
    for key, required in (
        ("stage", "sft"), ("finetuning_type", "lora"),
        ("do_train", True), ("do_eval", True),
        ("eval_strategy", "epoch"), ("save_strategy", "epoch"),
    ):
        if settings[key] != required:
            raise ValueError(f"This pipeline requires {key}={required!r}.")
    if settings.get("predict_with_generate"):
        raise ValueError("The pipeline performs generation through its own evaluation callback.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = Path(settings["model_name_or_path"]).name
    run_dir = Path(results_dir).resolve() / f"{name}-r{settings['lora_rank']}-{stamp}"
    settings["output_dir"] = str(run_dir / "adapter")
    return settings, run_dir


def _train(settings, run_dir, options, live_plot=False):
    run_dir.mkdir(parents=True, exist_ok=False)
    config_path = run_dir / "train.json"
    config_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    (run_dir / "train.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    options_path = run_dir / "pipeline-options.json"
    options_path.write_text(json.dumps(options, indent=2) + "\n", encoding="utf-8")

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    print(f"Run directory: {run_dir}", flush=True)
    points = []
    display_plot = _make_plot() if live_plot else None
    log_path = run_dir / "training.log"
    worker_args = [str(Path(__file__).resolve()), str(config_path), str(options_path)]
    commands = [[sys.executable, "-m", "torch.distributed.run", "--standalone",
                 "--nproc-per-node=1", *worker_args, "train"]]
    if options["predict_final"]:
        commands.append([sys.executable, *worker_args, "predict"])

    with log_path.open("x", encoding="utf-8") as log:
        for command in commands:
            with subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=env,
            ) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    if display_plot and line.startswith(_EVENT):
                        points.append(json.loads(line[len(_EVENT):]))
                        display_plot(points)
                if process.wait():
                    raise RuntimeError(f"{command[-1].capitalize()} failed. See {log_path}")
    if not (Path(settings["output_dir"]) / "adapter_config.json").is_file():
        raise RuntimeError(f"No adapter saved. See {log_path}")
    return config_path


def _make_plot():
    import matplotlib.pyplot as plt
    from IPython.display import display

    handle = display("Waiting for the first epoch's metrics…", display_id=True)

    def update(points):
        figure, (loss_ax, metric_ax) = plt.subplots(1, 2, figsize=(10, 3.5))
        for key, label in (("train_loss", "Train"), ("validation_loss", "Validation")):
            values = [(p["epoch"], p[key]) for p in points if p[key] is not None]
            if values:
                loss_ax.plot(*zip(*values), marker="o", label=label)
        for split in SPLITS:
            values = [(p["epoch"], p["splits"][split]["macro_f1"]) for p in points if split in p["splits"]]
            if values:
                metric_ax.plot(*zip(*values), marker="o", label=split)
        for axes, title in ((loss_ax, "Loss"), (metric_ax, "Overlap macro F1")):
            axes.set(xlabel="Epoch", title=title)
            if axes.lines:
                axes.legend()
        metric_ax.set_ylim(0, 1.05)
        figure.tight_layout()
        handle.update(figure)
        plt.close(figure)

    return update


def run_pipeline(
    training_config, data_dir, results_dir, *,
    gold_paths=None, gold_offset_unit=None, epoch_splits=("train", "validation"), epoch_limit=None,
    final_limit=None, max_new_tokens=1024, live_plot=True,
):
    """Train, evaluate each epoch, then export and score all splits using the final adapter."""
    epoch_splits = tuple(epoch_splits)
    if len(set(epoch_splits)) != len(epoch_splits) or any(split not in SPLITS for split in epoch_splits):
        raise ValueError(f"epoch_splits must contain distinct names from {SPLITS}.")
    for name, value in (("epoch_limit", epoch_limit), ("final_limit", final_limit)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer or None.")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer.")

    config_dir = Path.cwd()
    if isinstance(training_config, (str, Path)):
        config_path = Path(training_config).resolve()
        config_dir = config_path.parent
        training_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(training_config, dict):
        raise ValueError("Training configuration must contain a mapping.")

    if "training" in training_config or "evaluation" in training_config:
        training_settings = training_config.get("training")
        evaluation = training_config.get("evaluation", {})
        if not isinstance(training_settings, dict) or not isinstance(evaluation, dict):
            raise ValueError("The training and evaluation sections must be mappings.")
    else:
        training_settings, evaluation = training_config, {}

    evaluator_options = dict(evaluation)
    configured_paths = evaluator_options.pop("gold_paths", None)
    base_dir = config_dir if gold_paths is None else Path.cwd()
    paths = configured_paths if gold_paths is None else gold_paths
    if not isinstance(paths, dict) or set(paths) != set(SPLITS):
        raise ValueError(f"gold_paths must contain exactly {SPLITS}.")
    gold_paths = {
        split: str((base_dir / Path(path).expanduser()).resolve())
        for split, path in paths.items()
    }

    supported = {
        "text_column", "span_column", "gold_category_field", "gold_offset_unit",
        "quote_min_similarity", "category_max_edits",
    }
    unknown = evaluator_options.keys() - supported
    if unknown:
        raise ValueError(f"Unknown evaluation options: {sorted(unknown)}")
    if gold_offset_unit is not None:
        evaluator_options["gold_offset_unit"] = gold_offset_unit

    evaluator = LLMSpanEvaluator(gold_paths, match_by_task_id=True, **evaluator_options)
    settings, run_dir = _settings(training_settings, data_dir, results_dir)
    if settings["load_best_model_at_end"]:
        if "validation" not in epoch_splits:
            raise ValueError("Include validation in epoch_splits for best-model selection.")
        settings["metric_for_best_model"] = "eval_macro_f1"
        settings["greater_is_better"] = True
    for split in SPLITS:
        rows = read_split(data_dir, split)
        prepared_ids = {str(row["id"]).strip() for row in rows}
        gold_ids = set(evaluator.task_ids(split))
        if len(prepared_ids) != len(rows) or prepared_ids != gold_ids:
            raise ValueError(
                f"{split}: prepared rows must match the original gold task IDs exactly, "
                "with no duplicates. Reprepare from the corresponding original split."
            )
    del evaluator

    config_path = _train(settings, run_dir, {
        "epoch_splits": epoch_splits, "epoch_limit": epoch_limit,
        "max_new_tokens": max_new_tokens, "final_limit": final_limit, "predict_final": True,
        "gold_paths": gold_paths, "evaluator_options": evaluator_options,
    }, live_plot)
    return {
        "run_dir": run_dir,
        "train_config": config_path,
        "adapter": Path(settings["output_dir"]),
        "epoch_metrics": run_dir / "epoch-metrics.jsonl",
        "final_metrics": run_dir / "final-metrics.json",
        "predictions": {split: run_dir / f"{split}-predictions.jsonl" for split in SPLITS},
    }


def train_adapter(
    prepared_dir, runs_dir, *, cutoff_len,
    model="meta-llama/Llama-3.2-3B-Instruct", template="llama3", revision="main",
    lora_rank=16, lora_alpha=None, lora_dropout=0.0, lora_target="all",
    learning_rate=1e-4, epochs=2, max_steps=5, train_batch_size=1, eval_batch_size=1,
    gradient_accumulation_steps=8, warmup_ratio=0.03, lr_scheduler_type="cosine",
    seed=42, quantization_bit=None,
):
    """Run training with the original notebook signature and return train.json."""
    settings, run_dir = _settings({
        "cutoff_len": cutoff_len, "model_name_or_path": model, "template": template,
        "model_revision": revision, "lora_rank": lora_rank, "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout, "lora_target": lora_target,
        "learning_rate": learning_rate, "num_train_epochs": epochs, "max_steps": max_steps,
        "per_device_train_batch_size": train_batch_size, "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps, "warmup_ratio": warmup_ratio,
        "lr_scheduler_type": lr_scheduler_type, "seed": seed, "quantization_bit": quantization_bit,
    }, prepared_dir, runs_dir)
    return _train(settings, run_dir, {
        "epoch_splits": [], "epoch_limit": None, "max_new_tokens": 1024,
        "predict_final": False,
    })


def _epoch_callback(settings, options, run_dir):
    from dataclasses import fields
    from functools import partial

    import torch
    from llamafactory.chat.hf_engine import HuggingfaceEngine
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, GeneratingArguments, ModelArguments
    from llamafactory.model import load_tokenizer
    from transformers import TrainerCallback

    samples = {}
    for split in options["epoch_splits"]:
        rows = read_split(settings["dataset_dir"], split)
        limit = options["epoch_limit"]
        if limit is not None and len(rows) > limit:
            indices = sorted(random.Random(settings["seed"]).sample(range(len(rows)), limit))
            rows = [rows[index] for index in indices]
        samples[split] = rows

    evaluator = LLMSpanEvaluator(
        {split: options["gold_paths"][split] for split in samples},
        match_by_task_id=True, **options["evaluator_options"],
    ) if samples else None

    class EpochMetrics(TrainerCallback):
        def __init__(self):
            self.previous_step = 0
            self.bundle = None

        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            if not state.is_world_process_zero:
                return
            if state.global_step <= self.previous_step:
                return
            if "eval_loss" not in (metrics or {}):
                return

            step = state.global_step
            losses = [entry["loss"] for entry in state.log_history
                      if "loss" in entry and self.previous_step < entry["step"] <= step]
            report = {
                "epoch": state.epoch, "step": step,
                "train_loss": sum(losses) / len(losses) if losses else None,
                "validation_loss": metrics["eval_loss"], "splits": {},
            }
            if samples:
                if self.bundle is None:
                    # Construct only inference-related arguments. Re-parsing
                    # TrainingArguments here can reset the active AcceleratorState.
                    model_args, data_args, generating_args = (
                        argument_type(**{
                            field.name: settings[field.name]
                            for field in fields(argument_type)
                            if field.init and field.name in settings
                        })
                        for argument_type in (ModelArguments, DataArguments, GeneratingArguments)
                    )
                    self.bundle = load_tokenizer(model_args)
                    self.template = get_template_and_fix_tokenizer(self.bundle["tokenizer"], data_args)
                    self.generation = generating_args.to_dict()
                chat = partial(
                    HuggingfaceEngine._chat, model, self.bundle["tokenizer"],
                    self.bundle["processor"], self.template, self.generation,
                )
                was_training = model.training
                model.eval()
                try:
                    precision = torch.bfloat16 if args.bf16 else torch.float16
                    with torch.autocast("cuda", dtype=precision, enabled=args.bf16 or args.fp16):
                        for split, rows in samples.items():
                            path = run_dir / "epochs" / f"step-{step}" / f"{split}-predictions.jsonl"
                            predict_rows(
                                rows, lambda messages: chat(
                                    messages, input_kwargs={
                                        "do_sample": False, "max_new_tokens": options["max_new_tokens"],
                                    },
                                ),
                                path,
                            )
                            score = evaluator.evaluate(
                                path, split=split, epoch=state.epoch,
                                allow_subset=options["epoch_limit"] is not None,
                            )
                            report["splits"][split] = {"rows": len(rows), "macro_f1": score}
                finally:
                    model.train(was_training)

            if "validation" in report["splits"]:
                metrics["eval_macro_f1"] = report["splits"]["validation"]["macro_f1"]

            encoded = json.dumps(report, ensure_ascii=False)
            with (run_dir / "epoch-metrics.jsonl").open("a", encoding="utf-8") as output:
                output.write(encoded + "\n")
            print(_EVENT + encoded, flush=True)
            self.previous_step = step

    return EpochMetrics()


def _worker(config_path, options_path, action):
    config_path = Path(config_path)
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    options = json.loads(Path(options_path).read_text(encoding="utf-8"))
    run_dir = config_path.parent

    if action == "train":
        from llamafactory.train.tuner import run_exp

        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("Use a single Colab GPU process for this pipeline.")
        run_exp(args=settings, callbacks=[_epoch_callback(settings, options, run_dir)])
        return

    if action != "predict":
        raise ValueError(f"Unknown worker action: {action}")
    if not (Path(settings["output_dir"]) / "adapter_config.json").is_file():
        raise RuntimeError("Training finished without a saved adapter.")

    model = load_chat_model(settings, options["max_new_tokens"])
    evaluator = LLMSpanEvaluator(
        options["gold_paths"], match_by_task_id=True,
        **options["evaluator_options"],
    )
    scores = {}
    for split in SPLITS:
        rows = read_split(settings["dataset_dir"], split)[:options["final_limit"]]
        path = predict_rows(rows, model.chat, run_dir / f"{split}-predictions.jsonl")
        score = evaluator.evaluate(
            path, split=split, epoch="final", allow_subset=options["final_limit"] is not None,
        )
        scores[split] = {"rows": len(rows), "macro_f1": score}
        print(f"Saved {len(rows)} {split} predictions to {path}", flush=True)
    (run_dir / "final-metrics.json").write_text(
        json.dumps(scores, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    _worker(*sys.argv[1:])
