# Model inference and prediction records

Inference consumes partial XYZ in native PCN coordinates. The learned loaders use float32 arrays of shape `(B, 2048, 3)`, a boolean validity mask of shape `(B, 2048)`, and explicitly supplied JAX keys. A true mask value identifies an observed point. Use [the inference data contract and dataset setup](../data_processing/README.md) for released PCN observations.

## CPU KDE

Install [the light requirements](../team_completion/requirements-light.txt). The adapter fits only valid observed points and returns 16,384 float32 XYZ samples.

```python
import numpy as np

from baselines.kde import ObservationGaussianKDE
from team_completion.adapters import ObservationCompletionAdapter

with np.load("colmap/phase3_model_compare_20261204_211335/input_arrays.npz", allow_pickle=False) as example:
    partial, valid = example["partial"][0], example["mask"][0]

predictor = ObservationCompletionAdapter(ObservationGaussianKDE())
xyz = predictor.complete(partial, valid, seed=2026)
```

For your own data, pass the observed `(N, 3)` array and a boolean mask of length `N`. Preserve the original points and exclude padding. [KDE policy](../baselines/README.md)

## Frozen PCN-CVAE

Use the [CVAE requirements](../team_completion/requirements-cvae.txt) in a Python 3.11 Linux/CUDA12 environment. The reference inference bundle contains `manifest.json` and `weights.npz`, with seed 0 selected at 50,000 updates. The bundle is available through the authorized lab shared filesystem. There is currently no public download. From a lab checkout with access, use the default source below. A permitted local copy can be supplied using `--source /path/to/bundle`.

```bash
python -m team_completion fetch-weights --out weights/cvae16k_seed0_u050000
```

```python
import jax
import numpy as np

from team_completion import load_cvae_predictor

with np.load("colmap/phase3_model_compare_20261204_211335/input_arrays.npz", allow_pickle=False) as example:
    partial, valid = example["partial"], example["mask"]

predictor = load_cvae_predictor(checkpoint_path="weights/cvae16k_seed0_u050000")
keys = jax.random.split(jax.random.key(2026), len(partial))
xyz = predictor(partial, valid, keys)
```

The loader verifies tensor names, shapes, and the weight checksum. The single exported bundle differs from the three-seed aggregate used in the benchmark. [CVAE bundle identity and checksum](../team_completion/data/cvae16k_seed0_u050000.json)

## Paired FM2048 + RFNet16K

[The learned runtime lock](../experiments/cis5180_16k/requirements.lock.txt) and [paired loader](../experiments/cis5180_16k/api.py) describe the cluster-backed route. The loader restores the RFNet run at 120,000 updates and the exact seed-0 FM source at 50,000 updates, then applies Euler50 and ×8 refinement.

Supply the original RFNet run directory, config, latest-checkpoint pointer, checkpoint state and receipt. The RFNet config names the original generated-cache manifest, which in turn names the Stage 1 run and checkpoint. The predictor verifies hashes at each step. The cache manifest is required to restore the predictor. The generated training cloud array is used by training. Preserve the original paths and metadata in the verified lab environment. Public weight distribution and off-cluster relocation are pending. [Checkpoint identities](../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/pipeline_identity.json)

```python
from experiments.cis5180_16k.api import load_completion

predictor = load_completion("/path/to/original/rfnet-run")
xyz = predictor(partial, valid, keys)
```

## Scoring and export

The artifact format uses one `prediction.npz` with float32 `xyz`, plus `metadata.json` with the cohort ID, object ID, view, model, checkpoint, and seed. [Artifact implementation](../team_completion/artifacts.py)

Use `python -m team_completion --help` to list the export, evaluation, and rendering commands. The `evaluate` command takes the prepared PCN dataset, a directory of prediction records, and a fresh output directory. It enforces the frozen [development-validation cohort](../team_completion/data/pcn_cars_development_v1.json) by default. Ground truth is opened for scoring. [Scoring implementation](../team_completion/evaluation.py)
