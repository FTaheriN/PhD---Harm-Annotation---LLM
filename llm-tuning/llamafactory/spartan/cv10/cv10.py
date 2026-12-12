"""Prepare, run, and summarize tenfold multilabel CV on Spartan."""

import argparse
import csv
import json
import math
import random
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

FOLDS = 10
SPLITS = ("train", "validation", "test")
NO_HARM = "(no mapped categories)"
CATEGORY_MERGES = {
    "Public Opinion Manipulation": "Reputational Harm",
    "Toxic Content": "Overloading",
}
CODE_FILES = ("annotation_pipeline.py", "annotation_predictions.py",
              "prepare_dataset.py", "standard_overlap_eval.py")


def read_rows(path):
    with path.open(encoding="utf-8-sig") as file:
        rows = (
            [json.loads(line) for line in file if line.strip()]
            if path.suffix.lower() == ".jsonl" else json.load(file)
        )
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain an array of records or JSONL.")
    return rows


def save_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def task_key(value):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError("Expected a nonempty string or integer task ID.")
    return str(value).strip()


def map_post_labels(row):
    """Merge mapped categories in the fold snapshot and return its label set."""
    results = row["results"]
    if not isinstance(results, list):
        raise ValueError(f"Task {row['task_id']}: results must be a list.")
    labels = set()
    for result in results:
        span = result.get("value", result)
        categories = span.get("mapped_category")
        if not isinstance(categories, list) or not categories or any(
            not isinstance(name, str) or not name.strip() or name == NO_HARM
            for name in categories
        ):
            raise ValueError(f"Task {row['task_id']}: invalid mapped_category list.")
        mapped = list(dict.fromkeys(CATEGORY_MERGES.get(name, name) for name in categories))
        span["mapped_category"] = mapped
        labels.update(mapped)
    return labels or {NO_HARM}


def stratify(labels_by_post, seed):
    """Assign rare labels first, with fixed fold capacities and seeded ties."""

    if len(labels_by_post) < FOLDS:
        # Ten nonempty folds require at least ten posts.
        raise ValueError(f"At least {FOLDS} distinct tasks are needed.")

    # Use a local random generator so the same data and seed give the same split.
    rng = random.Random(seed)

    # Build an index from each category to the post indices that carry it.
    by_label = {}
    for index, labels in enumerate(labels_by_post):
        # A multi-label post is added to the index for every one of its labels.
        for label in labels:
            by_label.setdefault(label, set()).add(index)

    # For 103 posts and 10 folds, base = 10 and extra = 3.
    base, extra = divmod(len(labels_by_post), FOLDS)

    # Shuffle the fold numbers to choose which folds get one extra slot.
    fold_order = list(range(FOLDS))
    rng.shuffle(fold_order)
    larger = set(fold_order[:extra])

    # Set the initial capacity of each fold. True adds 1 and False adds 0.
    remaining = [base + (fold in larger) for fold in range(FOLDS)]

    # Save the original number of posts carrying each label.
    totals = {label: len(indices) for label, indices in by_label.items()}

    # Give each fold its own counter for the labels assigned so far.
    counts = [Counter() for _ in range(FOLDS)]

    # Give each fold its own list of assigned post indices.
    assignments = [[] for _ in range(FOLDS)]

    # As posts are assigned, by_label shrinks to contain only unassigned posts.
    while by_label:
        # Find the smallest remaining category count.
        smallest = min(len(indices) for indices in by_label.values())

        # Pick a category with that count. Sorting makes seeded ties reproducible.
        label = rng.choice(sorted(
            label for label, indices in by_label.items()
            if len(indices) == smallest
        ))

        # Take the unassigned posts carrying that category and randomize their order.
        candidates = sorted(by_label[label])
        rng.shuffle(candidates)

        # Assign each of those posts to a fold.
        for index in candidates:
            # Consider only folds that still have room.
            eligible = [fold for fold in range(FOLDS) if remaining[fold]]

            # Compute the ideal average count for this category in each fold.
            target = totals[label] / FOLDS

            # Rank folds by how far below the target they are for this label.
            # If that ties, prefer the fold with more free slots.
            priority = max(
                (target - counts[fold][label], remaining[fold])
                for fold in eligible
            )

            # If folds are still tied on both values, choose one using the seed.
            fold = rng.choice([
                fold for fold in eligible
                if (target - counts[fold][label], remaining[fold]) == priority
            ])

            # Put the post in that fold and use one slot.
            assignments[fold].append(index)
            remaining[fold] -= 1

            # Count every category on the post, including its other labels.
            counts[fold].update(labels_by_post[index])

            # Remove this post from every unassigned category list it belongs to.
            for assigned_label in labels_by_post[index]:
                by_label[assigned_label].remove(index)

                # Drop a category once it has no unassigned posts left.
                if not by_label[assigned_label]:
                    del by_label[assigned_label]

    # Restore the original dataset order within each fold.
    return [sorted(indices) for indices in assignments]


def prepare(
    config_path, results_root, sources, seed, *, instruction_prompt=None, categories_prompt=None,
):
    config_path = config_path.resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    training = config["training"]
    if training.get("resume_from_checkpoint") or training.get("adapter_name_or_path"):
        raise ValueError("Every CV fold must start from the base model. Remove resume and adapter paths.")
    if training.get("quantization_bit") not in (None, 4, 8):
        raise ValueError("Use YAML null, 4, or 8 for training.quantization_bit.")
    if config.get("spartan", {}).get("final_limit") is not None:
        raise ValueError("Set spartan.final_limit to null for full-split CV predictions.")

    evaluation = config["evaluation"]
    configured_gold = evaluation.pop("gold_paths", {})
    if evaluation.get("gold_category_field", "mapped_category") != "mapped_category":
        raise ValueError("CV requires evaluation.gold_category_field: mapped_category.")
    evaluation["gold_category_field"] = "mapped_category"
    if evaluation.get("text_column", "content") != "content" or evaluation.get("span_column", "results") != "results":
        raise ValueError("The prepared dataset converter expects content and results columns.")
    source_paths = (
        [source.resolve(strict=True) for source in sources] if sources
        else [(config_path.parent / path).resolve(strict=True) for path in configured_gold.values()]
    )
    if not source_paths:
        raise ValueError("Pass --source or set evaluation.gold_paths in the YAML.")

    rows, labels_by_post, seen = [], [], set()
    for source in source_paths:
        for original in read_rows(source):
            row = dict(original)
            row["task_id"] = row.get("task_id", row.get("id"))
            key = task_key(row["task_id"])
            if key in seen:
                raise ValueError(f"Duplicate task ID {key!r} in {source}.")
            seen.add(key)
            rows.append(row)
            labels_by_post.append(map_post_labels(row))

    assignments = stratify(labels_by_post, seed)
    model = Path(training["model_name_or_path"]).name
    results_root.mkdir(parents=True, exist_ok=True)
    experiment = results_root.resolve() / f"{model}_merged_cv10"
    if experiment.exists():
        raise FileExistsError(f"Experiment already exists: {experiment}. Use a new results root.")

    preparation = config["preparation"]
    context = preparation.get("include_thread_context", False)
    if type(context) is not bool:
        raise ValueError("preparation.include_thread_context must be true or false.")
    with TemporaryDirectory(dir=results_root) as temporary:
        stage = Path(temporary) / experiment.name
        stage.mkdir()
        for key, override in (
            ("instruction_path", instruction_prompt), ("categories_path", categories_prompt),
        ):
            prompt = (
                override.expanduser() if override is not None
                else config_path.parent / Path(preparation[key]).expanduser()
            ).resolve(strict=True)
            snapshot = f"{key}.txt"
            shutil.copyfile(prompt, stage / snapshot)
            preparation[key] = snapshot

        code = stage / "code"
        code.mkdir()
        script_dir = Path(__file__).resolve().parent
        for filename in CODE_FILES:
            shutil.copyfile(script_dir.parents[1] / "code" / filename, code / filename)
        for filename in ("cv10.py", "train-fold.sbatch"):
            shutil.copyfile(script_dir / filename, stage / filename)
        shutil.copyfile(config_path, stage / "source-config.yaml")
        (stage / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        folds = stage / "folds"
        folds.mkdir()
        categories = sorted({label for labels in labels_by_post for label in labels})
        distribution = []
        for fold, indices in enumerate(assignments, start=1):
            fold_rows = [rows[index] for index in indices]
            save_json(folds / f"fold-{fold:02d}.json", fold_rows)
            save_json(folds / f"fold-{fold:02d}-task-ids.json", [row["task_id"] for row in fold_rows])
            counts = Counter(label for index in indices for label in labels_by_post[index])
            for label in categories:
                distribution.append({
                    "fold": fold, "category": label, "posts": counts[label],
                    "fold_size": len(indices), "share": counts[label] / len(indices),
                })
        with (stage / "label-distribution.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=distribution[0])
            writer.writeheader()
            writer.writerows(distribution)
        save_json(stage / "cv-manifest.json", {
            "seed": seed, "sources": [str(path) for path in source_paths],
            "rows": len(rows), "folds": FOLDS, "category_merges": CATEGORY_MERGES,
            "role_rotation": {str(index): roles(index) for index in range(1, FOLDS + 1)},
        })
        stage.rename(experiment)
    return experiment


def roles(fold):
    validation = fold % FOLDS + 1
    return {
        "test": [fold], "validation": [validation],
        "train": [index for index in range(1, FOLDS + 1) if index not in (fold, validation)],
    }


def check(experiment):
    with (experiment / "label-distribution.csv").open(encoding="utf-8", newline="") as file:
        entries = list(csv.DictReader(file))
    folds = list(range(1, FOLDS + 1))
    sizes = {int(row["fold"]): row["fold_size"] for row in entries}
    counts = {(row["category"], int(row["fold"])): int(row["posts"]) for row in entries}
    print(f"{'Category':31}" + "".join(f"{fold:>6}" for fold in folds) + "   Total")
    print(f"{'All posts':31}" + "".join(f"{sizes[fold]:>6}" for fold in folds)
          + f"{sum(map(int, sizes.values())):>8}")
    for category in sorted({row["category"] for row in entries}):
        values = [counts[category, fold] for fold in folds]
        print(f"{category:31}" + "".join(f"{count:>6}" for count in values) + f"{sum(values):>8}")
    print("Counts are posts per label. One post can count toward several categories.")


def train_fold(experiment, fold, job_id):
    sys.path.insert(0, str(experiment / "code"))
    from annotation_pipeline import run_pipeline
    from prepare_dataset import check_model_lengths, prepare_from_config

    job_dir = experiment / f"fold-{fold:02d}-job-{job_id}"
    job_dir.mkdir(exist_ok=False)
    gold = job_dir / "gold"
    gold.mkdir()
    config = yaml.safe_load((experiment / "config.yaml").read_text(encoding="utf-8"))
    for key in ("instruction_path", "categories_path"):
        config["preparation"][key] = str(experiment / config["preparation"][key])

    role_folds = roles(fold)
    gold_paths = {}
    for split in SPLITS:
        path = gold / f"{split}.json"
        rows = [row for index in role_folds[split]
                for row in read_rows(experiment / "folds" / f"fold-{index:02d}.json")]
        save_json(path, rows)
        gold_paths[split] = str(path)
    config["evaluation"]["gold_paths"] = gold_paths
    fold_config = job_dir / "config.yaml"
    fold_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    save_json(job_dir / "fold-roles.json", role_folds)

    prepared = prepare_from_config(fold_config, job_dir / "prepared")
    training = config["training"]
    options = config.get("spartan", {})
    if options.get("check_lengths", True):
        check_model_lengths(
            prepared, training["model_name_or_path"], training["template"],
            training.get("cutoff_len", 2048), revision=training.get("model_revision", "main"),
        )
    result = run_pipeline(
        fold_config, prepared, job_dir,
        epoch_splits=("train", "validation"), epoch_limit=options.get("epoch_limit"),
        final_limit=None, max_new_tokens=options.get("max_new_tokens", 1024), live_plot=False,
    )
    save_json(job_dir / "result.json", {
        "fold": fold, "job_id": job_id, "run_dir": str(result["run_dir"]),
        "metrics": str(result["final_metrics"]),
        "predictions": {split: str(path) for split, path in result["predictions"].items()},
    })
    print(f"Completed fold {fold}: {result['run_dir']}", flush=True)


def summarize(experiment):
    ids_by_fold = {
        fold: {
            task_key(value) for value in json.loads(
                (experiment / "folds" / f"fold-{fold:02d}-task-ids.json").read_text(encoding="utf-8")
            )
        } for fold in range(1, FOLDS + 1)
    }
    total = sum(len(ids) for ids in ids_by_fold.values())
    if len(set.union(*ids_by_fold.values())) != total:
        raise ValueError("The saved folds contain overlapping task IDs.")
    scores = {split: [] for split in SPLITS}
    combined = {split: [] for split in SPLITS}
    for fold in range(1, FOLDS + 1):
        reports = sorted(experiment.glob(f"fold-{fold:02d}-job-*/result.json"))
        if len(reports) != 1:
            raise ValueError(f"Fold {fold} needs exactly one completed job, found {len(reports)}.")
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        metrics = json.loads(Path(report["metrics"]).read_text(encoding="utf-8"))
        for split, fold_numbers in roles(fold).items():
            predictions = read_rows(Path(report["predictions"][split]))
            expected = set.union(*(ids_by_fold[index] for index in fold_numbers))
            actual = {task_key(row["task_id"]) for row in predictions}
            if actual != expected or len(predictions) != len(expected):
                raise ValueError(f"Fold {fold}, {split}: predictions do not match the assigned task IDs.")
            score = metrics[split]["macro_f1"]
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Fold {fold}, {split}: invalid macro F1.")
            scores[split].append(score)
            combined[split].extend(
                {**row, "cv_test_fold": fold, "cv_split": split} for row in predictions
            )

    destination = experiment / "summary"
    if destination.exists():
        raise FileExistsError(f"Summary already exists: {destination}")
    with TemporaryDirectory(dir=experiment) as temporary:
        stage = Path(temporary) / "summary"
        stage.mkdir()
        summary = {}
        for split in SPLITS:
            values = scores[split]
            summary[split] = {
                "mean_macro_f1": statistics.mean(values), "std_macro_f1": statistics.stdev(values),
                "fold_macro_f1": values, "prediction_rows": len(combined[split]),
            }
            with (stage / f"{split}-predictions.jsonl").open("x", encoding="utf-8") as file:
                for row in combined[split]:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
        save_json(stage / "metrics.json", summary)
        stage.rename(destination)
    for split, metric in summary.items():
        print(f"{split}: mean macro F1 {metric['mean_macro_f1']:.4f} (SD {metric['std_macro_f1']:.4f})")
    print(f"Saved: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare")
    command.add_argument("config", type=Path)
    command.add_argument("results_root", type=Path)
    command.add_argument("--source", type=Path, action="append", default=[])
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--instruction-prompt", type=Path)
    command.add_argument("--categories-prompt", type=Path)
    for name in ("check", "train", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("experiment", type=Path)
    command = commands.choices["train"]
    command.add_argument("fold", type=int, choices=range(1, FOLDS + 1))
    command.add_argument("job_id", type=int)
    args = parser.parse_args()

    if args.command == "prepare":
        print(prepare(
            args.config, args.results_root, args.source, args.seed,
            instruction_prompt=args.instruction_prompt, categories_prompt=args.categories_prompt,
        ))
    elif args.command == "check":
        check(args.experiment.resolve(strict=True))
    elif args.command == "train":
        train_fold(args.experiment.resolve(strict=True), args.fold, args.job_id)
    else:
        summarize(args.experiment.resolve(strict=True))


if __name__ == "__main__":
    main()
