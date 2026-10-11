# 5810-Project-flow3d-reconstruction

Sparse 3D point-cloud reconstruction with conditional Flow Matching.

The data pipeline uses **released PCN partial/complete car pairs**. Inputs come directly
from the archive's `partial/` files. Complete targets retain all 16,384 points. Native
coordinates, point counts, camera views, and object splits are preserved.

Training contains 5,677 cars with eight supplied views each (45,416 pairs). Validation
contains 100 cars and test contains 150 cars, each with one supplied partial view.

All data preparation code, tests, dependencies, and visualization notebooks are in
[`data_processing/`](data_processing/README.md). Actual data stays in `data/`, models
in `models/`, run settings in `configs/`, and training/evaluation commands in `scripts/`.
The training CLI uses masked padding for the native scans and retains every released
target point. It trains the existing `ca_enc_fm` model on a single selected GPU.

From the repository root:

```bash
conda activate flax-nnx
python -m pip install -r data_processing/requirements.txt
python data_processing/download_data.py --archive ShapeNetCompletion.zip
python data_processing/check_data.py --verify-source
```

Open [`01_dataset_inspection.ipynb`](data_processing/notebooks/01_dataset_inspection.ipynb)
with the `flax-nnx` Jupyter kernel. It displays the supplied partial inputs alongside
their complete targets and lets you inspect each released training view.

The ZIP supplies all three splits. No separate LMDB download is needed. See the
[data workflow documentation](data_processing/README.md) for storage, verification,
loader interfaces, and the distinction between preserving all released points and
the original PCN trainer's partial-scan input cap.

```bash
python -m unittest discover -s data_processing/tests -v
```

Run the short pipeline test from the repository root:

```bash
conda activate flax-nnx
python scripts/train.py --config car_fm_pipeline_test --gpu 1 --check
python scripts/train.py --config car_fm_pipeline_test --gpu 1
```

Replace `1` with the physical GPU index shown by `nvidia-smi`. Selection happens
before JAX imports. `--check` only validates dependencies, settings, and real data
batches; it does not initialize a GPU or start training. The test config uses the
small model (width 128, three encoder layers, four decoder layers), batch size 4,
Adam at `1e-4` with 100 warmup updates, and a runtime target of approximately an
hour. After the first 100 updates it estimates a total step count from measured
steady throughput, accounting for setup and the five diagnostics. It then finishes
that count normally, even if the actual runtime differs. There is no elapsed-time
cutoff or process termination. The cosine schedule is adjusted to the chosen count
without resetting model or optimizer state. Resolved settings are saved to
`config.json`, and the estimate is recorded in `logs/metrics.jsonl`.
Use `--num-steps N` to select a fixed count instead of runtime estimation.

Five PNGs are saved at update 1, approximately 25%, 50%, 75%, and the final update
of the chosen step count. Each image shows the same validation car:
**official input / generated output / desired complete target**, with the same
camera. Input and target share native axis limits. Output axes expand when needed
to show every generated point, with the wider range labeled explicitly; this keeps
the reference cars readable before the model learns their scale. All input points
and all 16,384 output/target points are drawn.
All current FM configurations use 50 Euler steps and fixed noise seeds so
changes across snapshots reflect model changes. At each snapshot, exact KD-tree
Chamfer is recorded on eight fixed validation cars; the test split is not used.
W&B is enabled in the configurations with project `flow3d-car`. Training logs
scalars to W&B; progress images and point-cloud arrays stay local. Configure
your W&B login before starting a run. Set `use_wandb=False` for local logging or
`wandb_mode="offline"` to record W&B artifacts without connecting during a run.
Readiness checks and unit tests never start W&B runs.

Artifacts are written under `runs/car_fm_pipeline_test_<timestamp>/`:

```text
config.json, environment.json, run.json, summary.json
logs/metrics.jsonl
images/snapshot_01_step_0000001.png   # five triptychs; output arrays beside them
checkpoints/rolling/                 # latest full state
checkpoints/permanent/               # final full state
checkpoints/best/                    # best of the fixed validation snapshots
code/                               # source snapshot
```

The checkpoints include model parameters, model RNGs, optimizer state, and the
next dataset position. This is a pipeline diagnostic, not a converged benchmark.

The separate [`car_fm_refinement.py`](configs/car_fm_refinement.py) configuration
adds a conditional second stage, trained from cached first-stage outputs to a
geometrically reordered complete target. It freezes the existing **best**
checkpoint at step 58,608, uses 50 Euler steps per stage, and keeps the original
partial observation as conditioning. See the [refinement guide](docs/refinement.md)
for matching benchmarks, atomic cache preparation, evaluation, and commands.
Implementation checks do not start training or prepare the full cache.
