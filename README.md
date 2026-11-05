# PCN Car completion with Flow Matching

This project reconstructs a complete 3D car point cloud from a released partial
scan. Merlin maintains the Flow Matching model and research experiments; the team
baseline task is a small, observation-only **KDE baseline**.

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
- `data/` and `runs/`: local datasets and generated artifacts; keep them out of Git.
- `docs/experiments/`: local historical reports; not required for KDE onboarding.

Read [TEAM_COLLABORATION.md](docs/TEAM_COLLABORATION.md) for responsibilities,
KDE requirements, evaluation and the Git workflow. KDE needs ordinary NumPy/SciPy,
not JAX, Flax, CUDA, a GPU, or Merlin's checkpoint. There is no VAE task.
