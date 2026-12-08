# PCN Cars data preparation

The benchmark uses the PCN release of ShapeNet Cars (category `02958343`). Obtain the PCN archive through its upstream distribution with the applicable dataset terms. The original geometry, prepared tensors, and dataset archive live outside this repository. [PCN dataset access](https://github.com/wentaoyuan/pcn#pcn-point-completion-network) · [ShapeNet terms](https://huggingface.co/spaces/ShapeNet/README/blob/main/TERMS.md)

| Split | Objects | Released views per object |
| --- | ---: | --- |
| Train | 5,677 | 8, `00` through `07` |
| Development validation | 100 | One, `00` |

Train and validation keep their official object IDs. Complete targets have 16,384 XYZ points. Partial clouds preserve their released point order and native coordinates. Model batching pads up to 2,048 slots and supplies a boolean validity mask. [Cohort manifest](../team_completion/data/pcn_cars_development_v1.json)

## Use prepared train and validation data

Obtain the prepared `cars_official_v1` train/validation files and manifest through authorized storage. The expected root is `data/pcn/processed/cars_official_v1`. It holds `manifest.json` and the `train_*` and `val_*` data, ID, pair and offset files. `FLOW3D_DATA_ROOT` sets the data root for the shared trainer. Load only the relevant split.

```python
from data_processing import PointCloudDataset

dataset = PointCloudDataset(
    "data/pcn/processed/cars_official_v1", splits=("val",)
)
example = dataset.example("val", dataset.val_ids[0], view=0)
partial = example.observation
target = example.target
```

For training, use `splits=("train", "val")` with the loader or set `config.data_splits` before calling `PointCloudDataset.build(config)`. The historical loader defaults to all three official splits. The final benchmark uses only the development-validation split for scoring.

## Prepare the release archive

Install [preparation dependencies](requirements.txt). Check which archive and destinations the tool expects.

```bash
python data_processing/download_data.py --archive ShapeNetCompletion.zip --data-root ./data --dry-run
```

The historical preparation command extracts a local archive and may retrieve small split metadata. It processes all three official splits. Use it for an authorized full-release preparation only. The `--skip-check` switch skips the legacy post-preparation inspector, while extraction still covers all splits.

```bash
python data_processing/download_data.py --archive ShapeNetCompletion.zip --data-root ./data --skip-check
```

When all official raw source folders are already available, `python data_processing/prepare_data.py --data-root ./data --version cars_official_v1` prepares the same layout. Choose a fresh output version or workspace when retaining existing arrays. For development-only access, use the prepared train/validation subset and the explicit loader above. [Scoring and reproducibility](../docs/REPRODUCIBILITY.md)
