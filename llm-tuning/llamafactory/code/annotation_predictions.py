"""Prediction exports and external span-overlap evaluation for prepared Alpaca splits."""

import json
import math
from importlib import import_module
from numbers import Real
from datetime import datetime, timezone
from pathlib import Path

SPLITS = ("train", "validation", "test")


def read_split(data_dir, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    path = Path(data_dir) / f"{split}.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty JSON array in {path}.")
    for number, row in enumerate(rows, 1):
        if "id" not in row or row["id"] is None:
            raise ValueError(f"{path}, row {number}: missing id. Reprepare the split with IDs.")
    return rows


def normalize_annotations(answer):
    spans = answer.get("annotations") if isinstance(answer, dict) else None
    if not isinstance(spans, list):
        raise ValueError("Expected a JSON object with an annotations list.")

    normalized = []
    for index, span in enumerate(spans, 1):
        text = span.get("text") if isinstance(span, dict) else None
        categories = span.get("annotation_type") if isinstance(span, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Annotation {index} requires nonempty text.")
        if (
            not isinstance(categories, list)
            or not categories
            or any(not isinstance(category, str) or not category.strip()
                   for category in categories)
        ):
            raise ValueError(f"Annotation {index} requires a list of category names.")
        normalized.append({"span_text": text, "harm_category": categories})
    return normalized


def predict_rows(rows, chat, output_path):
    """Write one JSONL record per row using a callable with the ChatModel.chat API."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as output:
        for row in rows:
            prompt = "\n".join(part for part in (row["instruction"], row.get("input", "")) if part)
            response = chat([{"role": "user", "content": prompt}])[0]
            raw = response.response_text
            annotations, error = None, None
            try:
                annotations = normalize_annotations(json.loads(raw))
            except json.JSONDecodeError as exc:
                error = f"Invalid JSON: {exc.msg}"
            except ValueError as exc:
                error = str(exc)

            record = {
                "task_id": row["id"],
                "raw_output": raw,
                "annotations": annotations,
                "llm_error": error,
                "finish_reason": response.finish_reason,
                "expected": json.loads(row["output"]),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
    return output_path


def load_chat_model(settings, max_new_tokens):
    from llamafactory.chat import ChatModel

    args = {
        "model_name_or_path": settings["model_name_or_path"],
        "model_revision": settings.get("model_revision", "main"),
        "adapter_name_or_path": settings["output_dir"],
        "template": settings["template"],
        "finetuning_type": "lora",
        "infer_backend": "huggingface",
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
    }
    for key in ("enable_thinking", "trust_remote_code"):
        if key in settings:
            args[key] = settings[key]
    if settings.get("quantization_bit") is not None:
        args["quantization_bit"] = settings["quantization_bit"]
        args["quantization_method"] = settings.get("quantization_method", "bitsandbytes")
    return ChatModel(args)


def predict_test(train_config, max_new_tokens=1024, limit=5, *, split="test", prepared_dir=None):
    """Compatible with the original notebook helper, including split and data overrides."""
    train_config = Path(train_config)
    settings = json.loads(train_config.read_text(encoding="utf-8"))
    rows = read_split(prepared_dir or settings["dataset_dir"], split)[:limit]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    model = load_chat_model(settings, max_new_tokens)
    path = predict_rows(rows, model.chat, train_config.parent / f"{split}-predictions-{stamp}.jsonl")
    print(f"Saved {len(rows)} predictions to {path}")
    return path


def load_evaluator(reference):
    """Resolve an evaluator reference like 'standarad_overlap_eval:score_split'."""
    module_name, separator, function_name = reference.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("Use evaluator='module:function'.")
    evaluator = getattr(import_module(module_name), function_name)
    if not callable(evaluator):
        raise TypeError(f"{reference} is not callable.")
    return evaluator


def evaluate_predictions(path, evaluator):
    """Pass aligned prediction and gold lists to the external evaluator.

    Each list contains dictionaries with task_id and annotations. Annotations
    use span_text and harm_category. Invalid responses are counted as empty
    predictions and remain available verbatim in the prediction JSONL.
    The evaluator returns macro F1 as a number or {"macro_f1": number},
    on the 0 to 1 scale.
    """
    predicted, gold = [], []
    invalid_count = 0
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            annotations = row["annotations"]
            invalid = row["llm_error"] is not None or annotations is None
            invalid_count += int(invalid)
            predicted.append({
                "task_id": row["task_id"],
                "annotations": [] if invalid else annotations,
            })
            gold.append({
                "task_id": row["task_id"],
                "annotations": normalize_annotations(row["expected"]),
            })
    if not predicted:
        raise ValueError(f"No predictions in {path}")

    result = evaluator(predicted, gold)
    score = result["macro_f1"] if isinstance(result, dict) else result
    if (
        isinstance(score, bool) or not isinstance(score, Real)
        or not math.isfinite(score) or not 0 <= score <= 1
    ):
        raise ValueError("The overlap evaluator must return a finite macro F1 from 0 to 1.")
    return {"rows": len(predicted), "macro_f1": float(score), "invalid_predictions": invalid_count}
