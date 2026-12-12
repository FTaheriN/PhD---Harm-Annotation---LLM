# Ten-fold multilabel cross-validation on Spartan

Use this folder with the LLaMA-Factory workflow from repository revision
`a6bf443` or newer. Use the same Python module, `LF_ROOT` environment,
and Hugging Face cache as the other Spartan tuning jobs.

## Prepare and inspect the folds

Edit `training.example.yaml` or pass another tuning YAML. The existing
`evaluation.gold_paths` are pooled before making new folds. Alternatively,
pass one or more `--source` paths to original JSON or JSONL exports. Relative
paths inside the YAML are resolved from that YAML. Each original row must
have a distinct `task_id` (or `id`), `content`, and `results`.

A category counts once per post, even when several spans use it. The
splitter uses all `results[*].value.mapped_category` labels for each post,
including an indicator for posts with no spans. Before splitting, it merges
Public Opinion Manipulation into Reputational Harm and Toxic Content into
Overloading. The fold files keep these merged labels for training and scoring.
It assigns posts carrying
rare labels first and favors folds with fewer of the current label. Fold
sizes differ by at most one. Labels with fewer than ten supporting posts
will necessarily be absent from some folds.

```bash
CV=llm-tuning/llamafactory/spartan/cv10
PYTHON="$LF_ROOT/venv/bin/python"
ROOT=/scratch/punim0478/fatitaheri/tuning-results
CONFIG="$CV/training.example.yaml"

"$PYTHON" "$CV/cv10.py" prepare "$CONFIG" "$ROOT" --seed 42
EXPERIMENT="$ROOT/Qwen3.5-27B_merged_cv10"
"$PYTHON" "$CV/cv10.py" check "$EXPERIMENT"
```

Use the model's actual experiment name printed by `prepare` if you change
checkpoints. Each experiment contains original fold records, a task-ID
file per fold, `label-distribution.csv` with counts and shares, and the
role assignments in `cv-manifest.json`. It snapshots the training code,
batch file, prompts and config. Choose a new results root to prepare
another experiment for the same model.

## Submit the ten jobs

```bash
bash "$CV/submit-cv10.sh" "$EXPERIMENT" --time=08:00:00
```

The launcher submits one Slurm array with ten independently scheduled GPU
tasks. The default allows all ten to run concurrently when resources are
available. Set `CV_PARALLEL` to a smaller number to cap concurrency.
For example, `CV_PARALLEL=3 bash "$CV/submit-cv10.sh" "$EXPERIMENT"`.
Slurm logs are under `slurm/`. Each array task saves its original and
prepared splits, resolved config, training log, adapter, and final
predictions under `fold-NN-job-JOBID/`.

The array index is the test fold. The next fold, wrapping from 10 to 1,
is validation. The other eight are training. Every fold is used once as
test, once as validation, and eight times as training. Each model starts
from the same base checkpoint. Use `spartan.epoch_limit` to cap generation
during epoch evaluation if needed. Final predictions always cover all
records in each role.

## Aggregate after the jobs finish

```bash
"$PYTHON" "$EXPERIMENT/cv10.py" summarize "$EXPERIMENT"
```

The command requires one completed result per fold and checks prediction
task IDs against the assignment. It writes combined train, validation
and test JSONL files and a `summary/metrics.json` file with each fold's
overlap macro F1, the unweighted mean, and the sample standard deviation.
The combined test predictions contain one held-out prediction per post.
Training tasks appear eight times in the combined training file by design.
