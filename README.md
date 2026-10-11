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
The transferred flower training scripts still require integration with the PCN loader.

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
