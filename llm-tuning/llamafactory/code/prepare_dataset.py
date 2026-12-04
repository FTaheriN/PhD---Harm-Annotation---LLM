import argparse
import json
import re
import random
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments
from llamafactory.model import load_tokenizer



def token_lengths(row, tokenizer, processor, template):
    prompt = "\n".join(value for value in (row["instruction"], row["input"]) if value)
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": row["output"]},
    ]
    plugin = template.mm_plugin
    messages = plugin.process_messages(messages, [], [], [], processor)
    prefix, _ = plugin.process_token_ids([], [], [], [], [], tokenizer, processor)
    pairs = template.encode_multiturn(tokenizer, messages, None, None, False)

    # Mirrors the pinned SFT processor for text-only examples, before truncation.
    eos = int(template.efficient_eos)
    total = len(prefix) + eos + sum(len(source) + len(target) for source, target in pairs)
    response = eos + sum(len(target) for _, target in pairs)
    return total, response


def summarize(lengths):
    ordered = sorted(lengths)
    return {
        "median": ordered[ceil(len(ordered) * 0.50) - 1],
        "p95": ordered[ceil(len(ordered) * 0.95) - 1],
        "p99": ordered[ceil(len(ordered) * 0.99) - 1],
        "max": ordered[-1],
    }


def read_records(path):
    with path.open(encoding="utf-8-sig") as file:
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in file if line.strip()]
        else:
            rows = json.load(file)

    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name}: expected a nonempty JSON array or JSONL file.")
    return rows


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def check_model_lengths(prepared_dir, model, template_name, cutoff, revision="main",
                        splits=("train", "validation")):
    bundle = load_tokenizer(ModelArguments(
        model_name_or_path=model,
        model_revision=revision,
    ))
    tokenizer = bundle["tokenizer"]
    template = get_template_and_fix_tokenizer(
        tokenizer, DataArguments(template=template_name, cutoff_len=cutoff)
    )

    split_reports = {}
    for split in splits:
        totals, responses, over = [], [], []
        for number, row in enumerate(
            read_records(prepared_dir / f"{split}.json"), start=1
        ):
            total, response = token_lengths(
                row, tokenizer, bundle["processor"], template
            )
            totals.append(total)
            responses.append(response)
            if total > cutoff:
                over.append({"record": number, "tokens": total})

        split_reports[split] = {
            "rows": len(totals),
            "sequence_tokens": summarize(totals),
            "response_tokens": summarize(responses),
            "over_cutoff": len(over),
            "first_20_over_cutoff": over[:20],
        }
        print(
            f"{split}: max={max(totals)}, p99={split_reports[split]['sequence_tokens']['p99']}, "
            f"over {cutoff}={len(over)}/{len(totals)}"
        )

    report = {
        "model": model,
        "revision": revision,
        "template": template_name,
        "cutoff": cutoff,
        "splits": split_reports,
    }
    model_name = Path(model).name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = prepared_dir / f"lengths-{model_name}-{stamp}.json"
    write_json(report_path, report)
    print(f"Report saved to {report_path}")
    return report


def show_samples(prepared_dir, split="train", per_group=2, seed=42):
    groups = {"With annotations": [], "Empty annotations": []}

    for number, row in enumerate(
        read_records(prepared_dir / f"{split}.json"), start=1
    ):
        answer = json.loads(row["output"])
        group = "With annotations" if answer["annotations"] else "Empty annotations"
        groups[group].append((number, row, answer))

    rng = random.Random(seed)
    for group, rows in groups.items():
        print(f"\n{split} · {group} · {len(rows)} total")
        for number, row, answer in rng.sample(rows, min(per_group, len(rows))):
            print(f"\nRecord {number}")
            print("USER MESSAGE")
            print(row["instruction"] + "\n" + row["input"])
            print("\nASSISTANT ANSWER")
            print(json.dumps(answer, ensure_ascii=False, indent=2))



def load_prompt_files(instruction_path, categories_path, *, include_thread_context=False):
    template = instruction_path.read_text(encoding="utf-8-sig").strip()
    categories = categories_path.read_text(encoding="utf-8-sig").strip()

    if not categories:
        raise ValueError(f"Harm-category file is empty: {categories_path}")

    for placeholder in ("{categories}", "{text}"):
        if template.count(placeholder) != 1:
            raise ValueError(
                f"{instruction_path.name} must contain exactly one {placeholder}."
            )

    for placeholder in ("{thread_title}", "{preceding_post}"):
        expected = 1 if include_thread_context else 0
        if template.count(placeholder) != expected:
            raise ValueError(
                f"{instruction_path.name} must contain {expected} occurrence(s) of "
                f"{placeholder} with include_thread_context={include_thread_context}."
            )

    return template, categories


def render_prompt(template, categories, content, *, context=None):
    replacements = {"categories": categories, "text": content}
    if context is not None:
        replacements.update(context)
    return re.sub(
        r"\{(categories|text|thread_title|preceding_post)\}",
        lambda match: replacements[match.group(1)],
        template,
    )


def convert_split(path, template, categories, *, include_thread_context=False):
    examples = []
    positives = 0
    mismatch_count = 0
    first_mismatches = []

    for row_number, record in enumerate(read_records(path), start=1):
        location = f"{path.name}, record {row_number}"
        if not isinstance(record, dict):
            raise ValueError(f"{location}: expected an object.")

        content = record.get("content")
        results = record.get("results")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{location}: content must be nonempty text.")
        if not isinstance(results, list):
            raise ValueError(f"{location}: results must be a list.")

        ordered_annotations = []
        for result_number, result in enumerate(results, start=1):
            span_location = f"{location}, result {result_number}"
            value = result.get("value") if isinstance(result, dict) else None
            if not isinstance(value, dict):
                raise ValueError(f"{span_location}: expected a value object.")

            start = value.get("start")
            end = value.get("end")
            text = value.get("text")
            mapped_categories = value.get("mapped_category")
            if (
                not isinstance(mapped_categories, list)
                or not mapped_categories
                or any(
                    not isinstance(category, str) or not category.strip()
                    for category in mapped_categories
                )
            ):
                raise ValueError(
                    f"{span_location}: mapped_category must be a nonempty "
                    "list of category names."
                )

            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError(f"{span_location}: invalid start or end offset.")
            if not isinstance(text, str) or not text or text not in content:
                raise ValueError(f"{span_location}: span text must occur exactly in content.")

            if end > len(content) or content[start:end] != text:
                mismatch_count += 1
                if len(first_mismatches) < 20:
                    first_mismatches.append({
                        "record": row_number,
                        "result": result_number,
                    })

            ordered_annotations.append((start, {
                "text": text,
                "annotation_type": mapped_categories,
            }))

        ordered_annotations.sort(key=lambda item: item[0])
        annotations = [annotation for _, annotation in ordered_annotations]
        positives += bool(annotations)

        task_id = record.get("task_id", record.get("id"))
        if type(task_id) not in (int, str) or not str(task_id).strip():
            raise ValueError(f"{location}: missing a valid source task_id or id.")

        context = None
        if include_thread_context:
            context = {}
            for placeholder, field in (
                ("thread_title", "thread_title"),
                ("preceding_post", "preceding_post_content"),
            ):
                value = record.get(field)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{location}: {field} must be text or null.")
                context[placeholder] = value if value and value.strip() else "(Not provided.)"

        examples.append({
            "id": task_id,
            "instruction": render_prompt(template, categories, content, context=context),
            "input": "",
            "output": json.dumps(
                {"annotations": annotations},
                ensure_ascii=False,
                allow_nan=False,
            ),
        })

    return examples, {
        "rows": len(examples),
        "with_annotations": positives,
        "with_empty_annotations": len(examples) - positives,
        "offset_mismatch_count": mismatch_count,
        "first_20_offset_mismatches": first_mismatches,
    }


def prepare_splits(
    sources, destination, instruction_path, categories_path, *, include_thread_context=False
):
    template, categories = load_prompt_files(
        instruction_path, categories_path, include_thread_context=include_thread_context,
    )
    converted = {}
    checks = {}
    registry = {}

    for split, source in sources.items():
        converted[split], checks[split] = convert_split(
            source, template, categories, include_thread_context=include_thread_context,
        )
        registry[f"annotation_{split}"] = {
            "file_name": f"{split}.json",
            "formatting": "alpaca",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
            },
        }

    destination.mkdir(parents=True, exist_ok=False)
    for split, rows in converted.items():
        write_json(destination / f"{split}.json", rows)
        check = checks[split]
        print(
            f"{split}: {check['rows']} rows, "
            f"{check['with_empty_annotations']} empty, "
            f"{check['offset_mismatch_count']} offset mismatches"
        )

    write_json(destination / "dataset_info.json", registry)
    write_json(destination / "conversion_report.json", checks)
    return destination

def prepare_from_config(config_path, destination):
    """Prepare the original gold splits named in the pipeline YAML."""
    import yaml

    config_path = Path(config_path).expanduser().resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    preparation = config["preparation"]
    include_thread_context = preparation.get("include_thread_context", False)
    if type(include_thread_context) is not bool:
        raise ValueError("preparation.include_thread_context must be true or false.")

    def resolve_path(value):
        return (config_path.parent / Path(value).expanduser()).resolve()

    sources = {
        split: resolve_path(path)
        for split, path in config["evaluation"]["gold_paths"].items()
    }
    return prepare_splits(
        sources,
        Path(destination),
        resolve_path(preparation["instruction_path"]),
        resolve_path(preparation["categories_path"]),
        include_thread_context=include_thread_context,
    )
