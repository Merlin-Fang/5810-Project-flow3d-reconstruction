# PCN Car completion with Flow Matching

This project reconstructs a complete 3D car point cloud from a released partial
scan. The team compares an observation-only **KDE baseline**, the completed
**PCN-CVAE16K**, and **FM2048 + PDR-style RFNet16K** after its active training
finishes. Merlin maintains the learned models; KDE remains an independent,
lightweight teammate task.

## Team inference and prediction interchange

Read [MODEL_INFERENCE_API.md](docs/MODEL_INFERENCE_API.md) for the tested public
CVAE loader, dependency-light prediction format, shared evaluation, matched
figures and NPY/PLY export. The public loader is:

```python
from team_completion import load_cvae_predictor
predictor = load_cvae_predictor(checkpoint_path="weights/cvae16k_seed0_u050000")
# predictor(partial_float32_B2048x3, valid_bool_mask_B2048, explicit_jax_key)
```

The default reference is CVAE training seed 0, selected update 50K. Its inference
bundle is available on lab shared storage; weights are not in Git or GitHub
release assets. Follow the guide's exact copy/checksum instructions before
running a fresh clone. KDE needs only NumPy/SciPy and the artifact/evaluation
tools; it never needs to load this predictor.

The primary CVAE result is **CD-L1 =0.009884490±0.000020597**, mean/sample SD over
three independent training seeds on 100 development-validation cars, not a
held-out test result or the result of this single default checkpoint. The final
FM/RFNet predictor is not published while its training is incomplete.

We use PCN / ShapeNet Car (`02958343`): **5,677 training objects × 8 released views
= 45,416 training pairs**, plus **100 validation cars using view 00**. Complete
targets contain **16,384 XYZ points**. Partial scans retain their original point
counts, point order and native coordinates; no synthetic observations or extra
normalization are used.

## Dataset

Obtain `ShapeNetCompletion.zip` separately using the **PCN Dataset** links in
[PoinTr's dataset instructions](https://github.com/yuxumin/PoinTr/blob/master/DATASET.md).
The existing `data_processing/download_data.py` expects that local archive; it does
**not** download the ZIP automatically.

Inspect the existing setup command without opening geometry or preparing data:

```bash
python data_processing/download_data.py --archive ShapeNetCompletion.zip --dry-run
```

The real legacy preparation command processes **all three official splits**.
It must not be run during train/validation-only work that prohibits official-test
access. Use Merlin's existing prepared `cars_official_v1` train/validation files
for the KDE handoff. See the authoritative [dataset guide](data_processing/README.md)
for the preparation commands, folder structure, safe loading and hash checks.

From the repository root, the current local loader supports:

```python
from data_processing import PointCloudDataset

dataset = PointCloudDataset(
    "data/pcn/processed/cars_official_v1", splits=("train", "val")
)
example = dataset.example("val", dataset.val_ids[0], view=0)
partial = example.observation  # [N, 3], unpadded released partial XYZ
complete = example.target     # [16384, 3], GT for evaluation only
```

The shared data change includes explicit `splits=` loading and validation; no
FM configuration or research helper is needed. Keep `splits=("train", "val")`:
the historical default still loads all three splits. See the
[dataset guide](data_processing/README.md#loading-without-official-test-access).

## Project layout

- [`data_processing/`](data_processing/README.md): existing PCN preparation and loader.
- [`models/`](models/): Flow Matching models.
- [`configs/`](configs/): research configurations.
- [`scripts/`](scripts/): existing training/evaluation entry points.
- [`src/flow3d/`](src/flow3d/): training, evaluation and visualization utilities.
- [`team_completion/`](docs/MODEL_INFERENCE_API.md): frozen CVAE inference and
  NumPy-only prediction handoff, adapters, scoring and rendering.
- `data/` and `runs/`: local datasets and generated artifacts; keep them out of Git.
- `docs/experiments/`: local historical reports; not required for KDE onboarding.

Read [TEAM_COLLABORATION.md](docs/TEAM_COLLABORATION.md) for responsibilities,
preserved KDE requirements and the isolated Git workflow. The shared inference
guide is authoritative for cross-model artifacts and evaluation. KDE needs
ordinary NumPy/SciPy, not JAX, Flax, CUDA, a GPU, or Merlin's checkpoint.
