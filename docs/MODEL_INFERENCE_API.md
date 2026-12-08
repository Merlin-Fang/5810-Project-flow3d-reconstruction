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

## Reference bundles

| Archive | Checkpoint identity | Extracted files |
| --- | --- | --- |
| `pcn_cvae16k.zip` | PCN-CVAE, seed 0, selected update 50,000 | `pcn_cvae16k/{manifest.json,config.json,weights.npz,README.txt}` |
| `fm2048_rfnet16k.zip` | FM seed 0 at 50,000, paired RFNet at 120,000 | `fm2048_rfnet16k/manifest.json`, `README.txt`, and `{fm,rfnet}/{config.json,weights.npz}` |

The archive download links will be available after the release assets are uploaded and cleared for redistribution. The reference CVAE inference bundle is also available through authorized institutional storage. Both ZIPs are intended for the matching source revision. The bundled configs are byte-exact copies of the original configs. The portable loaders rely on the architecture and integrity metadata rather than the historical paths recorded in those files.

Place the two archives and `SHA256SUMS.txt` in a fresh directory and run:

```bash
sha256sum --check SHA256SUMS.txt
unzip pcn_cvae16k.zip -d weights
unzip fm2048_rfnet16k.zip -d weights
```

Use the [learned runtime lock](../experiments/cis5180_16k/requirements.lock.txt) for the Linux/Python 3.11 JAX environment. GPU is the default for the examples. To use CPU explicitly, set `JAX_PLATFORMS=cpu` before importing JAX and pass `allow_cpu=True`. The paired model is substantially slower on CPU. The original benchmark timings are from RTX 6000 Ada.

## Frozen PCN-CVAE

The reference prior-only export folds around 1,024 predicted centers. It contains the original inference-active tensors and omits the training posterior. The loader checks the frozen graph, tensor names, shapes, and weight checksum. This single checkpoint is distinct from the reported three-seed aggregate. [Bundle identity](../team_completion/data/cvae16k_seed0_u050000.json)

```python
import jax
import numpy as np

from team_completion import load_cvae_predictor

with np.load("colmap/phase3_model_compare_20261204_211335/input_arrays.npz", allow_pickle=False) as example:
    partial, valid = example["partial"], example["mask"]
key = jax.random.PRNGKey(2026)[None]
predictor = load_cvae_predictor(checkpoint_path="weights/pcn_cvae16k")
xyz = predictor(partial, valid, key)
```

Use the direct seed above for the recorded SUV. For synthetic benchmark objects, use `team_completion.cvae.object_key` and the recorded cohort and inference protocol.

## Paired FM2048 + RFNet16K

The extracted bundle loads the selected FM and RFNet as one pair. The original run uses the generated-source cache manifest to bind the two stages. Export verifies that manifest and both model state hashes. Import checks the recorded pair identity, source hashes, exact config bytes, tensor metadata, and reconstructed parameter hashes. The generated training array, optimizer state, and training RNG/counters are absent. The inference key comes from the caller.

```python
from experiments.cis5180_16k.portable import load_portable_completion

# Reuse partial, valid, and key from the SUV example above.
predictor = load_portable_completion("weights/fm2048_rfnet16k")
xyz = predictor(partial, valid, key)
```

The portable path leaves the [archived-run checkpoint loader](../experiments/cis5180_16k/api.py) unchanged. It verifies the [portable identity](../experiments/cis5180_16k/portable_identity.json) and has no runtime dependency on an Orbax checkpoint directory, dataset, or generated cache. [Original paired checkpoint record](../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/pipeline_identity.json) · [CPU-only exporter](../scripts/export_pretrained.py)

## Numerical verification

The exporter compared the portable tensors against the exact restored source states. On the saved SUV partial with key 2026, CPU CVAE matched the saved CUDA prediction to a maximum coordinate error of `2.68e-7` native units. The original FM/RFNet states and the portable states produced bit-for-bit identical coarse and dense outputs on CPU. The resulting cloud differed from the saved CUDA prediction by CD-L1 `0.008415`. Use CPU for local inference, and use the recorded CUDA runtime for benchmark replay. Portable bundle replay on that CUDA backend remains to be verified.

## Scoring and export

The artifact format uses one `prediction.npz` with float32 `xyz`, plus `metadata.json` with the cohort ID, object ID, view, model, checkpoint, and seed. [Artifact implementation](../team_completion/artifacts.py)

Use `python -m team_completion --help` to list the export, evaluation, and rendering commands. The `evaluate` command takes the prepared PCN dataset, a directory of prediction records, and a fresh output directory. It enforces the frozen [development-validation cohort](../team_completion/data/pcn_cars_development_v1.json) by default. Ground truth is opened for scoring. [Scoring implementation](../team_completion/evaluation.py)
