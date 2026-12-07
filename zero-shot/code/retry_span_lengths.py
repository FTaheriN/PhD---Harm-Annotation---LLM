"""Select and atomically repair retryable span predictions."""

import argparse
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ingest import iter_posts


def read_predictions(path, *, interrupted=False):
    records = {}
    with path.open("rb") as file:
        for number, raw_line in enumerate(file, start=1):
            if not raw_line.strip():
                continue
            try:
                line = raw_line.decode("utf-8")
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if interrupted and not raw_line.endswith(b"\n"):
                    print(f"Ignoring an unfinished final line in {path}.")
                    break
                raise ValueError(f"{path}:{number}: invalid JSONL record") from exc
            task_id = row["task_id"]
            if type(task_id) not in (int, str) or not str(task_id).strip():
                raise ValueError(f"{path}:{number}: invalid task_id")
            if task_id in records:
                raise ValueError(f"{path}:{number}: duplicate task_id {task_id!r}")
            records[task_id] = (row, line)
    return records


def needs_retry(row, mode):
    if mode == "missing":
        return False
    if mode == "missing-and-errors":
        return row.get("llm_error") is not None
    return row.get("llm_error") in ("ValidationError", "GenerationLengthLimit")


def prepare(predictions, dataset, id_field, output, mode="length"):
    originals = read_predictions(predictions, interrupted=mode != "length")
    retry_ids = {
        task_id for task_id, (row, _) in originals.items() if needs_retry(row, mode)
    }
    selected = {}
    for post in iter_posts(dataset, id_field=id_field, strict_tasks=True):
        task_id = post[id_field]
        if task_id in retry_ids or (mode != "length" and task_id not in originals):
            if task_id in selected:
                raise ValueError(f"Duplicate source record for task_id {task_id!r}")
            selected[task_id] = post
    if missing := retry_ids.difference(selected):
        raise ValueError(f"{len(missing)} retry IDs are missing from {dataset}.")
    if not selected:
        raise SystemExit(f"No matching work remains for {mode} in {predictions}.")
    with output.open("x", encoding="utf-8") as file:
        json.dump(list(selected.values()), file, ensure_ascii=False)
    missing_count = sum(task_id not in originals for task_id in selected)
    print(f"Selected {missing_count} missing records and {len(selected) - missing_count} errors.")


def merge(predictions, retries, mode="length"):
    retry_rows = read_predictions(retries)
    with predictions.with_name(predictions.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        originals = read_predictions(predictions, interrupted=mode != "length")
        additions = retry_rows.keys() - originals.keys()
        if additions and mode == "length":
            raise ValueError("Retry output contains task IDs absent from the original file.")

        replacements = {
            task_id: line for task_id, (row, line) in retry_rows.items()
            if task_id in originals and needs_retry(originals[task_id][0], mode)
            and row.get("llm_error") is None and isinstance(row.get("annotations"), list)
        }
        if replacements or additions:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=predictions.parent,
                prefix=f".{predictions.name}.", delete=False,
            ) as file:
                staged = Path(file.name)
                try:
                    for task_id, (_, line) in originals.items():
                        line = replacements.get(task_id, line)
                        file.write(line if line.endswith("\n") else line + "\n")
                    for task_id, (_, line) in retry_rows.items():
                        if task_id in additions:
                            file.write(line if line.endswith("\n") else line + "\n")
                    file.close()
                    os.chmod(staged, predictions.stat().st_mode & 0o777)
                    staged.replace(predictions)
                finally:
                    staged.unlink(missing_ok=True)
    print(f"Appended {len(additions)} missing rows and replaced {len(replacements)} errors in {predictions}.")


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
    for command in (select, update):
        command.add_argument("--mode", choices=("length", "missing", "missing-and-errors"), default="length")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.predictions, args.dataset, args.id_field, args.output, args.mode)
    else:
        merge(args.predictions, args.retries, args.mode)


if __name__ == "__main__":
    main()
