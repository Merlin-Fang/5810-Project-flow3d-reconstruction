# Data processing

The car dataset uses the released PCN partial scans paired with the released complete
clouds. Every XYZ coordinate and the original point order are preserved. No complete
cloud is used to generate an input, no point selection is performed, no noise is added,
and no additional coordinate normalization is applied.

| Split | Objects | Released views per object | Input/target pairs |
| --- | ---: | ---: | ---: |
| Train | 5,677 | 8 (00–07) | 45,416 |
| Validation | 100 | 1 (00) | 100 |
| Test | 150 | 1 (00) | 150 |

Targets have 16,384 points. Training inputs contain 225–2,048 points (median 798), validation inputs 594–2,040
(median 807.5), and test inputs 501–2,040 (median 1,393.5). Object identities
come from the [published PCN split metadata](https://github.com/yuxumin/PoinTr/blob/master/data/PCN/PCN.json).
All views of one object remain within its official split.

## Files

| File | Purpose |
| --- | --- |
| `download_data.py` | Extract both partial and complete car folders from the local ZIP; verify archive CRCs and prepare pairs. |
| `prepare_data.py` | Prepare pairs from already extracted folders and published split metadata. |
| `prepare.py` | PCD reading, exact pairing validation, ragged array storage, hashing, and atomic publication. |
| `dataset.py` | Memory-mapped source scans, complete targets, packed batches, and traversal of every released training view. |
| `splits.py` | Published object splits, canonical IDs, leakage detection, and seeded ordering of training pairs. |
| `check_data.py` | Verify storage and source coordinates; save an official partial/complete figure and report. |
| `visualization.py` | Shared-camera plots and nearest-neighbor spacing summaries. |
| `notebooks/01_dataset_inspection.ipynb` | Native partial/complete comparisons, all eight training views, source equality checks, and object/view/camera controls. |
| `requirements.txt` | Data and notebook dependencies. |
| `tests/` | Source preservation, view coverage, split integrity, ragged batches, PCD formats, and archive boundaries. |
| `legacy_icons.py` | User-transferred flower loader retained for the original donor task; not part of the PCN pipeline. |

Datasets stay in `../data/`, run configurations in `../configs/`, and the transferred
training/evaluation scripts in `../scripts/`. Generated inspection images and reports
are saved in `../runs/data_inspection/`.

## Prepare and inspect

From the repository root, with the existing `flax-nnx` environment:

```bash
python -m pip install -r data_processing/requirements.txt
python data_processing/download_data.py --archive ShapeNetCompletion.zip
python data_processing/check_data.py --verify-source
python -m unittest discover -s data_processing/tests -v
```

`--test-archive` is an alias for `--archive`; both process all three splits. The ZIP
already supplies training, validation, and test; no extra LMDB download is used.
Existing raw files are compared with archive sizes and CRCs before reuse. The script
extracts cars only, including every released partial view. Complete-only archives
are rejected. Existing prepared versions must satisfy the new paired-data protocol.

If the source folders are already extracted:

```bash
python data_processing/prepare_data.py --version cars_official_v1
```

`FLOW3D_DATA_ROOT` or `--data-root` selects another data location. Preparation never
overwrites a published version; select a new `--version` when source files change.

```text
data/pcn/raw/
  PCN.json
  {train,val,test}/complete/02958343/<model>.pcd
  {train,val,test}/partial/02958343/<model>/<view>.pcd

data/pcn/processed/cars_official_v1/
  {train,val,test}_complete.npy    # [objects, 16384, 3], target stored once per object
  {train,val,test}_partial.npy     # [total supplied partial points, 3]
  {train,val,test}_offsets.npy     # start/end of each partial scan
  {train,val,test}_ids.json
  {train,val,test}_pairs.json      # object, camera view, raw partial/complete file paths
  manifest.json                   # protocol, counts, source hashes, prepared hashes
```

The archive is unnecessary for loading or rebuilding the car subset once both raw
folders have been extracted. Keep it if its other object categories are needed later.

## Loader interface

```python
from configs.car_fm_main import get_config
from data_processing import PointCloudDataset

dataset = PointCloudDataset.build(get_config())
example = dataset.example("train", dataset.train_ids[0], view=3)
# example.observation is the exact released view 03; example.target is all 16,384 points.

for batch in dataset.iter_epoch(0, batch_size=8):
    packed_scans = batch.observations       # [1, sum(observation_lengths), 3]
    lengths = batch.observation_lengths     # [batch_size]
    targets = batch.targets                # [batch_size, 16384, 3]
```

An epoch covers all 45,416 training view/target pairs. Only pair order is shuffled;
scan contents never change. `start_batch` reproduces a resume position.
`iter_split("val")` and `iter_split("test")` use the single published view per object.

Packed observations and lengths follow the original PCN batching representation.
The [original PCN trainer](https://github.com/wentaoyuan/pcn/blob/master/train.py) sets
an input cap of 3,000, and its [loader](https://github.com/wentaoyuan/pcn/blob/master/data_util.py)
randomly selects points from longer **partial scans**. All car inputs in this archive have at most 2,048 points, so the original 3,000-point
cap would not truncate any of them. This pipeline retains each scan in full and
preserves point order rather than applying extra resampling.
The transferred FM trainer still needs an adapter for variable-length observations;
it must consume lengths or masks rather than silently resample these inputs. The
pipeline does not launch training.

Open `notebooks/01_dataset_inspection.ipynb`, select the `flax-nnx` kernel, and run all
cells. Controls choose the published split, object, camera view, and plotting angle.
