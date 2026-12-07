"""Select labeled demonstrations and run span annotation with the vLLM client."""

import argparse
import json
import logging
import os
import random
import re
from pathlib import Path
from glob import escape
from tqdm import tqdm

from classify_llm import LLMClassifier, PROMPTS_DIR
from ingest import iter_posts

SHOT_COUNT = 6
CATEGORY_MAP = {
    "Public Opinion Manipulation": "Reputational Harm",
    "Toxic Content": "Overloading",
}


def map_categories(categories, allowed, task_id, field):
    if not isinstance(categories, list) or any(not isinstance(name, str) for name in categories):
        raise ValueError(f"Task {task_id}: {field} must be a list of category names.")
    mapped = [CATEGORY_MAP.get(name, name) for name in categories]
    if unknown := set(mapped) - allowed:
        raise ValueError(f"Task {task_id}: unknown categories in {field}: {sorted(unknown)}.")
    return list(dict.fromkeys(mapped))


def gold_answer(row, allowed_categories):
    spans = row["annotations"]
    if spans is None and row["gold_label"] == 0:
        spans = []
    if isinstance(spans, str):
        spans = json.loads(spans)
    if isinstance(spans, dict):
        spans = spans["annotations"]
    if not isinstance(spans, list):
        raise ValueError(f"Task {row['task_id']}: annotations must contain a list.")

    annotations = []
    for span in spans:
        value = span.get("value", span) if isinstance(span, dict) else None
        if not isinstance(value, dict):
            raise ValueError(f"Task {row['task_id']}: annotation must be an object.")
        text = value.get("text", value.get("span_text"))
        labels = value.get("annotation_type", value.get("harm_category", value.get("mapped_category", value.get("labels"))))
        if not isinstance(text, str) or not text or text not in row["content"]:
            raise ValueError(f"Task {row['task_id']}: annotation text must occur in content.")
        labels = map_categories(labels, allowed_categories, row["task_id"], "annotation labels")
        if not labels:
            raise ValueError(f"Task {row['task_id']}: annotated spans need at least one category.")
        annotations.append({"text": text, "annotation_type": labels})
    return {"annotations": annotations}


def load_examples(path, allowed_categories):
    if not path.is_file():
        raise FileNotFoundError(f"Example file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        examples = list(iter_posts(
            path.parent,
            glob=escape(path.name),
            id_field="task_id",
            strict_tasks=True,
        ))
    else:
        examples = list(iter_posts(path, id_field="task_id", strict_tasks=True))
    validate_ids(examples, "example pool")
    for row in examples:
        label = row["gold_label"]
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"Task {row['task_id']}: gold_label must be 0 or 1.")
        categories = map_categories(
            row["gold_categories"], allowed_categories, row["task_id"], "gold_categories",
        )
        row["gold_categories"] = categories
        row["answer"] = gold_answer(row, allowed_categories)
        span_categories = {
            category for span in row["answer"]["annotations"] for category in span["annotation_type"]
        }
        if set(categories) != span_categories or bool(categories) != bool(label):
            raise ValueError(
                f"Task {row['task_id']}: gold_label, gold_categories, and annotations disagree."
            )
    return examples


def validate_ids(rows, description, id_field="task_id"):
    seen = set()
    for row in rows:
        task_id = str(row[id_field]).strip()
        if task_id in seen:
            raise ValueError(f"Duplicate ID {task_id!r} in {description}.")
        seen.add(task_id)


def select_examples(examples, required, task_id, content, seed):
    rng = random.Random(f"{seed}:{str(task_id).strip()}")
    eligible = [
        row for row in examples
        if str(row["task_id"]).strip() != str(task_id).strip() and row["content"] != content
    ]
    positives = [row for row in eligible if row["gold_label"] == 1]
    negatives = [row for row in eligible if row["gold_label"] == 0]
    if min(len(positives), len(negatives)) < SHOT_COUNT:
        raise ValueError(
            f"Task {task_id}: need six eligible positives and negatives, "
            f"found {len(positives)} positive and {len(negatives)} negative."
        )
    rng.shuffle(positives)

    def cover(uncovered, remaining, slots):
        if not uncovered:
            return rng.sample(remaining, slots)
        if not slots:
            return None
        # Choose an uncovered category and try its candidates in seeded random order.
        category = rng.choice(sorted(uncovered))
        for index, row in enumerate(remaining):
            if category not in row["gold_categories"]:
                continue
            selected = cover(
                uncovered.difference(row["gold_categories"]),
                remaining[:index] + remaining[index + 1:],
                slots - 1,
            )
            if selected is not None:
                return [row, *selected]
        return None

    selected = cover(required, positives, SHOT_COUNT)
    if selected is None:
        raise ValueError(
            f"Task {task_id}: six eligible positives cannot cover "
            f"{', '.join(sorted(required))}."
        )
    return selected + rng.sample(negatives, SHOT_COUNT)


def demonstration_text(examples):
    sections = ["\n\n## Labeled examples\nHere are some samples for you to learn from. Do not copy any spans from these examples."]
    for number, row in enumerate(examples, 1):
        answer = json.dumps(row["answer"], ensure_ascii=False)
        sections.append(f"Example {number}\n## Forum Post\n<post>\n{row['content']}\n</post>\nOutput:\n{answer}\n")
    sections.append(
        "Return only the JSON answer for the original post above the examples."
        "Copy spans only from that post."
    )
    return "\n".join(sections)


class FewShotClassifier(LLMClassifier):
    def annotate_with_examples(self, content, template, categories, allowed, examples):
        self.demonstrations = demonstration_text(examples)
        return self.annotate_spans(content, template, categories, allowed)

    def _request_completion(self, messages, schema, max_tokens, *, span_mode=False):
        message = messages[0]
        messages = [{**message, "content": message["content"] + self.demonstrations}]
        return super()._request_completion(messages, schema, max_tokens, span_mode=span_mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--task-id-field", default="task_id")
    parser.add_argument("--span-annotations", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--vllm-url")
    parser.add_argument("--model")
    parser.add_argument("--thinking-budget", type=int, default=0)
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    handlers = [logging.StreamHandler()]
    if args.log_file:
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    logger = logging.getLogger(__name__)

    template = (PROMPTS_DIR / "span_harm_category_prompt.txt").read_text(encoding="utf-8")
    categories = (PROMPTS_DIR / "harm_categories.txt").read_text(encoding="utf-8")
    category_names = re.findall(r"(?m)^\s*\*\*([^:\n]+):\*\*", categories)
    allowed = set(category_names)
    if not allowed or len(allowed) != len(category_names):
        raise ValueError("Expected unique category headings such as **Content Leakage:**.")
    if any(template.count(field) != 1 for field in ("{categories}", "{text}")):
        raise ValueError("Expected one {categories} and one {text} placeholder.")

    examples = load_examples(Path(os.environ["FEW_SHOT_FILE"]), allowed)
    required = {category for row in examples for category in row["gold_categories"]}
    seed = int(os.environ.get("FEW_SHOT_SEED", "42"))
    rows = list(iter_posts(args.data_dir, id_field=args.task_id_field, strict_tasks=True))
    if not rows:
        raise ValueError("Inference dataset is empty.")
    validate_ids(rows, "inference dataset", args.task_id_field)
    plans = [
        select_examples(examples, required, row[args.task_id_field], row["content"], seed)
        for row in rows
    ]
    logger.info("Selected six positives and six negatives for %d posts (seed %d).", len(rows), seed)
    logger.info("Required categories: %s", ", ".join(sorted(required)))
    if args.dry_run:
        return

    classifier = FewShotClassifier(
        base_url=args.vllm_url, model=args.model, thinking_budget=args.thinking_budget,
    )
    with args.output.open("x", encoding="utf-8") as output:
        for row, shots in tqdm(zip(rows, plans), total=len(rows), desc="Annotating posts"):
            result = classifier.annotate_with_examples(row["content"], template, categories, allowed, shots)
            record = {
                "task_id": row[args.task_id_field],
                **result,
                "few_shot_task_ids": [shot["task_id"] for shot in shots],
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()