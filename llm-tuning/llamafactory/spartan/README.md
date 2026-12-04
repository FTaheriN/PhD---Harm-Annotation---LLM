# Train on Spartan

Use these files with the Colab pipeline and context-aware converter from
`main` (revision `391a70f` or later). The batch job uses one GPU and runs the
same training, overlap evaluation, and prediction export as Colab. Epoch
metrics are logged to disk.

## Set up once on Spartan

Load a Python 3.11 module available on your allocation. From the repository root:

```bash
export LF_ROOT=/absolute/spartan/project/path/llamafactory-env
export LF_REF=7af909522a951e3ad9f022ea6f88b6755257eaa5
bash llm-tuning/llamafactory/run/setup-llamafactory.sh
```

For a previously populated model cache, export `HF_HOME` pointing to its
parent directory (for example `/absolute/spartan/path/llm-serving/hf-cache`).
Its `hub/` subdirectory holds the model snapshots. Otherwise the job uses
`RESULTS_ROOT/hf-cache`. The same Python module and `LF_ROOT` should be in
your environment when submitting.

## Submit a run

Copy the sample YAML and edit the gold paths, model, and tuning settings.
You can also use a notebook YAML after replacing its Drive paths with
Spartan paths. Relative paths are resolved from the chosen YAML directory.

```bash
bash llm-tuning/llamafactory/spartan/submit.sh \
  llm-tuning/llamafactory/spartan/training.example.yaml \
  /absolute/spartan/project/path/tuning-results \
  --account=YOUR_SPARTAN_ACCOUNT
```

The default partition and QoS follow the existing Spartan script. Append
Slurm overrides such as `--constraint=YOUR_GPU_CONSTRAINT` or `--time=12:00:00`
for the allocation you need. The sample runs five optimizer steps with
limited generation. For full training set `training.max_steps: -1`,
`spartan.epoch_limit: null`, and `spartan.final_limit: null`. Use YAML
`quantization_bit: null` for unquantized LoRA.

## Outputs

- `prepared-data/<instruction-stem>--<category-stem>/` is shared across
  model runs. A complete cache is reused. A lock prevents concurrent
  jobs from preparing it twice. If gold data or prompts change under the
  same name, archive that dataset directory or use a different results
  root before submitting.
- `slurm/` contains one log per job.
- `runs/<dataset>/<learning-rate-cutoff-mode>/<model-rank-timestamp>/`
  contains the resolved training config, adapter, training log, metrics
  and prediction JSONL files.
