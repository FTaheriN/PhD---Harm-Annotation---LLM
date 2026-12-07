"""Select and atomically repair retryable span predictions."""

import argparse
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ingest import iter_posts


def read_predictions(path):
    records = {}
    with path.open(encoding="utf-8", newline="") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = row["task_id"]
            if type(task_id) not in (int, str) or not str(task_id).strip():
                raise ValueError(f"{path}:{number}: invalid task_id")
            if task_id in records:
                raise ValueError(f"{path}:{number}: duplicate task_id {task_id!r}")
            records[task_id] = (row, line)
    return records


def needs_retry(row):
    return row.get("llm_error") in ("ValidationError", "GenerationLengthLimit")


def prepare(predictions, dataset, id_field, output):
    ids = {
        task_id for task_id, (row, _) in read_predictions(predictions).items()
        if needs_retry(row)
    }
    if not ids:
        raise SystemExit(f"No ValidationError or GenerationLengthLimit rows found in {predictions}.")
    selected = {}
    for post in iter_posts(dataset, id_field=id_field, strict_tasks=True):
        task_id = post[id_field]
        if task_id in ids:
            if task_id in selected:
                raise ValueError(f"Duplicate source record for task_id {task_id!r}")
            selected[task_id] = post
    if missing := ids.difference(selected):
        raise ValueError(f"{len(missing)} retry IDs are missing from {dataset}.")
    with output.open("x", encoding="utf-8") as file:
        json.dump(list(selected.values()), file, ensure_ascii=False)
    print(f"Selected {len(selected)} retry records.")


def merge(predictions, retries):
    retry_rows = read_predictions(retries)
    with predictions.with_name(predictions.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        originals = read_predictions(predictions)
        if retry_rows.keys() - originals.keys():
            raise ValueError("Retry output contains task IDs absent from the original file.")

        replacements = {
            task_id: line for task_id, (row, line) in retry_rows.items()
            if row.get("llm_error") is None and isinstance(row.get("annotations"), list)
            and needs_retry(originals[task_id][0])
        }
        if replacements:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=predictions.parent,
                prefix=f".{predictions.name}.", delete=False,
            ) as file:
                staged = Path(file.name)
                try:
                    for task_id, (_, line) in originals.items():
                        file.write(replacements.get(task_id, line))
                    file.close()
                    os.chmod(staged, predictions.stat().st_mode & 0o777)
                    staged.replace(predictions)
                finally:
                    staged.unlink(missing_ok=True)
    print(f"Replaced {len(replacements)} of {len(retry_rows)} attempted rows in {predictions}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("prepare")
    select.add_argument("predictions", type=Path)
    select.add_argument("dataset", type=Path)
    select.add_argument("id_field")
    select.add_argument("output", type=Path)
    update = commands.add_parser("merge")
    update.add_argument("predictions", type=Path)
    update.add_argument("retries", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.predictions, args.dataset, args.id_field, args.output)
    else:
        merge(args.predictions, args.retries)


if __name__ == "__main__":
    main()
