# PCN Car dataset guide

Use the existing released PCN partial/complete pipeline. Do not generate partial
observations from GT, add normalization, subsample the targets or replace this
loader for the KDE baseline. Run commands from the repository root using an
already working Python environment with NumPy. KDE and the shared exact metric
add SciPy; no JAX/Flax or GPU environment is needed for the loader itself.

## Source and dataset contract

The **PCN Dataset** section of
[PoinTr's dataset instructions](https://github.com/yuxumin/PoinTr/blob/master/DATASET.md)
links the [ShapeNetCompletion gateway](https://gateway.infinitescript.com/?fileName=ShapeNetCompletion)
and an alternative mirror. Obtain the archive manually and save it as
`ShapeNetCompletion.zip`. The gateway uses a browser/JavaScript landing page.
The archive must include both `partial/` and `complete/` PCD folders; a
complete-only archive, LMDB download or ShapeNet-55 dataset is not this input.
The gateway was checked with HTTP HEAD only. A fresh-machine archive download
and full-release preparation were not performed during this review.

Official object membership comes from
[PoinTr's PCN.json](https://github.com/yuxumin/PoinTr/blob/master/data/PCN/PCN.json).
Canonical car IDs are `02958343/<model_id>`. All views of an object stay in its
official split; do not make a random split of partial views.

| Collaboration split | Objects | Released views per object | Pairs |
| --- | ---: | ---: | ---: |
| Training | 5,677 | 8 (`00`–`07`) | 45,416 |
| Validation | 100 | 1 (`00`) | 100 |

Every complete target has shape `[16384,3]`, float32. Training scans contain
225–2,048 points and validation scans 594–2,040 points in the current release.
They retain source order and native XYZ. There is no extra centering, rescaling,
noise or observation synthesis. Figures use Y as the vertical axis; do not infer
physical units or apply a new coordinate transform.

## Existing preparation commands and their scope

`download_data.py` extracts a **local ZIP**; it does not fetch that ZIP. If missing,
the script can fetch the small official split metadata file. These entry points
are the original implementation, not a new team pipeline.

The following is safe for inspecting paths only, even before obtaining the ZIP:

```bash
python data_processing/download_data.py --archive ShapeNetCompletion.zip --data-root ./data --dry-run
```

**The actual legacy commands below process training, validation AND official
test. They are documented for reproducibility, not authorized for this restricted
KDE handoff. Do not run them while test access is prohibited.**

```bash
# Full-release preparation from the separately obtained local archive:
python data_processing/download_data.py --archive ShapeNetCompletion.zip --data-root ./data --skip-check

# Alternative, only if the complete released source folders already exist:
python data_processing/prepare_data.py --data-root ./data --version cars_official_v1
```

Use `--skip-check` because the legacy automatic `check_data.py` step defaults to
`car_fm_main`, a configuration absent from GitHub main at `ec5a4dc`. That checker
also inspects all splits and is unnecessary for the KDE workflow; use the explicit
train/validation verification below instead. **`--skip-check` does not restrict
extraction/preparation to train/validation.** No change to the preparer is needed.

The archive may have an enclosing directory such as `ShapeNetCompletion/`.
Recognized members include `train/complete/02958343/<id>.pcd` and
`train/partial/02958343/<id>/00.pcd` through `07.pcd`; validation uses `00.pcd`.
Extraction also recognizes `valid` as the validation directory name. It checks
car-file counts, unsafe paths, duplicate destinations and archive CRCs.

For current collaboration, Merlin should share the existing prepared
**train/validation files plus `manifest.json`**, using private storage outside Git.
No official-test arrays or raw test geometry are needed for the explicit loader
below. Do not reprepare data merely to onboard a teammate. `check_data.py` and the
historical inspection notebook can inspect all splits; do not run them blindly
for this train/validation-only task.

`FLOW3D_DATA_ROOT` or the scripts' `--data-root` chooses the root. Keep the version
`cars_official_v1`. `prepare_data.py` rejects an existing output rather than
overwriting it; `download_data.py` may verify/reuse an existing version, including
its test split. Do not delete a working version to resolve a setup error.

## Expected directories

The legacy full release has `{train,val,test}` source folders and arrays. The
train/validation subset needed by the teammate is:

```text
data/pcn/raw/                         # only needed for source preparation/checks
  PCN.json
  train/complete/02958343/<model>.pcd
  train/partial/02958343/<model>/{00,...,07}.pcd
  val/complete/02958343/<model>.pcd
  val/partial/02958343/<model>/00.pcd

data/pcn/processed/cars_official_v1/
  train_complete.npy                 # [5677,16384,3]
  train_partial.npy                  # [sum of training scan lengths,3]
  train_offsets.npy                  # [45417], boundaries for 45416 scans
  train_ids.json
  train_pairs.json
  val_complete.npy                   # [100,16384,3]
  val_partial.npy                    # [sum of validation scan lengths,3]
  val_offsets.npy                    # [101]
  val_ids.json
  val_pairs.json
  manifest.json
```

Raw sources, arrays, archives, cached predictions and checkpoints belong in local
ignored directories or private artifact storage, not Git. Source paths recorded
in pair metadata may still refer to Merlin's machine; ordinary loading reads the
prepared arrays and does not need those raw paths to exist.

## Loading without official test access

The shared loader supports explicit split selection. It is ordinary NumPy code
and does not import the FM model:

```python
from data_processing import PointCloudDataset

dataset = PointCloudDataset(
    "data/pcn/processed/cars_official_v1",
    splits=("train", "val"),
)
assert len(dataset.train_ids) == 5677
assert len(dataset.val_ids) == 100
assert len(dataset.pairs["train"]) == 45416
assert not set(dataset.train_ids) & set(dataset.val_ids)

train = dataset.example("train", dataset.train_ids[0], view=7)
validation = dataset.example("val", dataset.val_ids[0], view=0)
partial = validation.observation      # [N,3], released view00; KDE input
complete = validation.target          # [16384,3], evaluation only

for object_id in dataset.val_ids:
    example = dataset.example("val", object_id, view=0)
    # Fit KDE only to example.observation; use example.target only for scoring.
```

`PointCloudDataset.build(config)` remains the existing FM interface. When using
it, set `config.data_splits = ("train", "val")` before construction; no new config
file is needed. Teammates can use the direct constructor above and avoid FM
configuration dependencies entirely.

The shared commit includes the generic split-selection changes in `dataset.py`
and `splits.py`. GitHub main at `ec5a4dc` predates that API; after this change is
merged, a fresh clone can use these examples without experimental FM files.
Historical calls that omit `splits=` retain their original all-split behavior.
If an older checkout rejects `splits=`, obtain the shared revision rather than
removing the argument and inadvertently loading test geometry.

The loader returns ragged scans, without zero padding. Packed batches retain
lengths; the existing FM adapter in `batching.py` creates padded arrays and boolean
masks. KDE should use `example.observation` directly and never treat padded zeros
as observations. The original adapter and FM model are unchanged by this cleanup.

## Check train/validation agreement using existing metadata

Share the dataset version, official ID lists and the following stored checksums.
This snippet rechecks **only explicit train/validation files**; it does not open
or hash official test geometry. Use it after the safe loader construction above:

```python
import hashlib
import json
from data_processing.prepare import sha256_file

manifest = dataset.manifest
print("Version:", dataset.path.name)
print("Recorded manifest fingerprint:", manifest["fingerprint"])
for split in ("train", "val"):
    for suffix in ("complete.npy", "partial.npy", "offsets.npy", "ids.json", "pairs.json"):
        name = f"{split}_{suffix}"
        actual = sha256_file(dataset.path / name)
        assert actual == manifest["prepared_files"][name], name
        if suffix != "pairs.json":
            print(name, actual)
    pair_order = [[r["object_id"], int(r["view"])] for r in dataset.pairs[split]]
    print(split, "canonical pair-order SHA256:", hashlib.sha256(
        json.dumps(pair_order, separators=(",", ":")).encode()
    ).hexdigest())
```

Both collaborators should match the array/ID checksums, exact canonical IDs and
pair order. A copied prepared version should retain its original manifest.
Independent preparation can produce a different **overall** manifest fingerprint
because pair JSON files contain absolute source paths. Therefore, do not use that
single fingerprint alone to reject otherwise identical geometry. Compare the
train/validation array hashes and canonical pair order above. Pair-file checksums
are checked against each local manifest but need not match between independently
prepared roots. Do not edit manifests to force agreement.

Raw-source hashes are already recorded in `manifest["source_files"]`. If the raw
files are present, this optional spot-check uses only explicit train/validation
paths (do not iterate over all source entries):

```python
for split in ("train", "val"):
    pair = dataset.pairs[split][0]
    for key in ("partial_source", "complete_source"):
        source = pair[key]
        assert sha256_file(source) == manifest["source_files"][source]["sha256"]
```

The shared official `PCN.json` metadata used for the existing dataset has SHA256
`ead83212d420fcee5fc461603e76bb88131f3faadeb6132e8657cfa04386c9d2`.
The existing preparer fetches the upstream master URL when this file is missing;
it does not pin a remote revision automatically. Compare metadata/ID membership
and train/validation hashes before calling an independent preparation identical.
No full ZIP checksum was computed here, since that would read test payloads too.

## Common setup errors

| Symptom | Minimal response |
| --- | --- |
| Missing `ShapeNetCompletion.zip` | Obtain it separately from the linked PCN source; the script does not download it. For this handoff, request the prepared train/validation files from Merlin. |
| Wrong/missing `manifest.json` | Check `data_root/pcn/processed/cars_official_v1`; ask for the matching prepared files instead of creating a synthetic dataset. |
| Unexpected keyword `splits` | Use the shared loader revision containing split selection; do not fall back to all-split loading. |
| Missing NumPy/SciPy import | Use an existing Python environment with those packages, or report the missing dependency; do not alter Merlin's research environment. |
| Wrong counts, checksum failure or overlapping IDs | Stop comparison and check archive/version/transfer integrity; do not repair by resampling or rewriting metadata. |
| Missing raw files during source verification | The recorded source paths belong to another machine; prepared-array loading does not require raw files. Avoid the legacy all-split checker. |
| Attempted overwrite | Preserve the existing dataset; do not delete it or regenerate it as an onboarding step. |

Existing lightweight tests use temporary synthetic fixtures, including synthetic
split labels; they do not require official geometry or launch training:

```bash
python -m unittest data_processing.tests.test_data_pipeline data_processing.tests.test_download_data -v
```

See [TEAM_COLLABORATION.md](../docs/TEAM_COLLABORATION.md) for KDE requirements and
responsibilities. No environment installation or research-training step is part
of this onboarding guide.
