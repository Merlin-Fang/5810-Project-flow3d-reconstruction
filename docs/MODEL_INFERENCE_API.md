# Shared inference and prediction handoff

This is the canonical team interface for **observation-only KDE**, the completed
**PCN-CVAE16K**, and **FM2048 + PDR-style RFNet16K** after its training finishes.
The interoperability boundary is a small NumPy/JSON prediction record. KDE does
not need JAX, Flax, CUDA, a neural checkpoint or any FM training code.

The verified three-training-seed CVAE result is **CD-L1 = 0.009884490 ±
0.000020597**, mean and sample SD on the same 100 development-validation cars.
This is not a held-out test result. The default shared CVAE is **training seed 0,
selected update 50,000**, whose own single-sample development CD-L1 is 0.009890420.
Do not attribute the three-seed mean to one checkpoint.

## Backend separation and dependencies

Use Python 3.11 from the repository root. The versions below were verified in the
existing environment and a clean checkout layout; no research environment was
modified and no new virtualenv installation was performed during this handoff.
Install into your own environment if needed:

```bash
# KDE, artifact export, shared scoring and figures only:
python -m pip install -r team_completion/requirements-light.txt

# CVAE only, in a separate CUDA12-capable Linux environment:
python -m pip install -r team_completion/requirements-cvae.txt
```

The light stack is NumPy 2.4.6, SciPy 1.17.1 and Matplotlib 3.10.9. CVAE adds the
verified JAX 0.10.1 / Flax 0.12.7 stack. `team_completion` and its artifacts,
adapters/evaluation modules import no ML framework. The optional CVAE module is
loaded only when its loader is called. Shared scoring reuses
[`chamfer_distance`](../src/flow3d/evaluation/metrics.py), unchanged.

The old preparation package is pinned by the active GPU3 training run. The
public loader therefore lives in the separate `team_completion` namespace;
`experiments.cis5180_16k.__init__` and active training sources were not changed.
The frozen inference-only graph retains the audited encoder/prior/decoder
mathematics and parameter values, verified bit for bit. It contains no posterior,
loss, optimizer, training RNG, dataset loader or FM model dependency.

## Frozen CVAE contract

Actual signatures:

```python
load_cvae_predictor(*, checkpoint_path, allow_cpu=False)
predictor(partial, mask, key)
predictor.complete(partial_xyz, partial_mask=None, *, seed)
```

| Value | Specification |
|---|---|
| `partial` | float32 `(B,2048,3)`, native released XYZ |
| `mask` | bool `(B,2048)`; **True means a real observation** |
| `key` | Explicit JAX PRNG key, or uint32 `(2,)` / per-object `(B,2)` keys |
| Return | JAX float32 `(B,16384,3)` |
| `complete` input | Single float32 `(N,3)`,1≤N≤2048, optional bool `(N,)` mask |
| `complete` return | NumPy float32 `(16384,3)` |
| Inference | Conditional prior only; no GT/posterior or data-split access |

Padding values are ignored wherever the mask is False. Each example needs at
least one finite valid point. The single-object wrapper only adds zero padding;
it rejects inputs longer than 2048 rather than truncating/resampling. There is no
hidden centering, alignment, normalization, coordinate transform or postprocessing.
Input float64 and numeric masks are rejected so dtype/mask mistakes stay visible.

`complete(...,seed=2026)` is a direct single-object PRNG seed. For canonical
cohort reproduction use `object_key` below: SHA256 of `object_id|view0`, first 4
bytes little-endian, folded into `PRNGKey(base_seed)`. Base 2026 is the primary
one-draw policy. Keep training seed 0 distinct from inference seed 2026. Repeated
same-key inference is deterministic on the verified stack; cross-version/device
bitwise equality is not promised. CPU execution requires explicit
`allow_cpu=True` and is outside the bitwise CUDA verification.

## Get the published inference bundle

The model is available on the lab shared filesystem:

```text
/scratch/cis5180-team-merlinf/cvae16k_seed0_u050000/
  manifest.json
  weights.npz
```

`weights.npz` is 26,942,692 bytes, containing 7,254,659 inference-active parameters.
SHA256:

```text
d06df63798d521881d856b2582bd5e42aa2aaec063e3c1445cb7f5751cb6ecd1
```

This directory is readable on the lab server without access to Merlin's private
repository ancestors. [Reference identity/configuration](../team_completion/data/cvae16k_seed0_u050000.json)
and source model/receipt hashes are in Git; weights are not. Original training
checkpoints remain intact. Optimizer, posterior parameters and training RNG are
excluded. The bundle validates its checksum, tensor names/shapes and frozen graph.

Copy and verify it from an on-server clone:

```bash
python -m team_completion fetch-weights --out weights/cvae16k_seed0_u050000
```

There is **no GitHub release weight download**: the connected GitHub publisher
supports source commits but not binary release uploads, and local HTTPS upload
credentials are unavailable. **A fresh off-server clone cannot infer until the
bundle is obtained.** Transfer the above directory through your authorized lab
file-transfer workflow, then use `fetch-weights --source` with its actual copied
directory. Off-server transfer was not exercised here. Do not substitute pilot,
final 60K, or another seed's weights for this named reference.

## Same 100 development cars and a working CVAE example

Obtain the existing prepared `cars_official_v1` files and manifest as described
in the [dataset guide](../data_processing/README.md). The checked-in
[ordered cohort manifest](../team_completion/data/pcn_cars_development_v1.json)
contains all 100 exact canonical IDs, view 0, and prepared validation geometry
hashes. The loader/evaluator uses only explicit `splits=("val",)` and checks the
ID order and geometry hashes. It never opens official-test data. KDE bandwidth
development may load explicit train/val, keeping those objects disjoint.

These commands and the Python block were tested against the published bundle
and a clean checkout layout. From the repo root, choose an available GPU first;
the example uses idle GPU 2. **Do not use GPU3 while the current FM job is active.**

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_enable_scatter_determinism_expander=true --xla_gpu_enable_triton_gemm=false'
mkdir -p runs/team_api_example
python -m team_completion example --data data/pcn/processed/cars_official_v1 --object-id 02958343/1166b049a7230db9f50f5d46dfed0533 --out runs/team_api_example/input.npz
```

```python
import numpy as np
from team_completion import load_cvae_predictor
from team_completion.cvae import object_key
from team_completion.artifacts import export_prediction

object_id = "02958343/1166b049a7230db9f50f5d46dfed0533"
predictor = load_cvae_predictor(checkpoint_path="weights/cvae16k_seed0_u050000")
with np.load("runs/team_api_example/input.npz", allow_pickle=False) as inputs:
    completed = predictor(inputs["partial"], inputs["mask"],
                          object_key(2026, object_id)[None])
xyz = np.asarray(completed)[0]
assert xyz.shape == (16384, 3) and xyz.dtype == np.float32
record = export_prediction(
    "runs/team_api_example/predictions", xyz,
    model_name="pcn_cvae16k", model_version="v1",
    training_seed=0, inference_seed=2026, object_id=object_id, view=0,
    checkpoint={"id": predictor.metadata["id"],
                "sha256": predictor.metadata["weights_sha256"]},
    reproducibility={"rng": "JAX", "policy": "cvae_fold_in_object_v1",
                     "base_seed": 2026},
)
print(record)
```

For a complete100-car CVAE export, use a new output directory:

```bash
python -m team_completion export-cvae --data data/pcn/processed/cars_official_v1 --checkpoint weights/cvae16k_seed0_u050000 --seed 2026 --out runs/cvae_team_predictions
```

The bounded handoff check exercised 3 objects with `--limit 3`; the API examples
and exported metric replay cover the same behavior. A fresh full 100-car
reevaluation was unnecessary because all selected outputs were previously
verified. Do not rerun over an existing export: files are created exclusively.

## KDE adapter without JAX

Wrap the teammate's existing function with
`ObservationCompletionAdapter(complete_valid)`. It passes only the valid observed
`(N,3)` float32 XYZ and an integer seed to `complete_valid(valid_xyz, seed=...)`,
and enforces a finite float32 `(16384,3)` return. It never passes GT.

The following **tested format mock is not KDE** and must not be reported as a
KDE result. It demonstrates padding semantics, deterministic NumPy sampling and
the exact adapter interface without prescribing/changing the teammate's method:

```python
import numpy as np
from team_completion.adapters import ObservationCompletionAdapter
from team_completion.artifacts import stable_object_seed

def format_mock(valid_xyz, *, seed):
    rng = np.random.default_rng(seed)
    return valid_xyz[rng.integers(0, len(valid_xyz), 16384)]

with np.load("runs/team_api_example/input.npz", allow_pickle=False) as inputs:
    seed = stable_object_seed(2026, "02958343/1166b049a7230db9f50f5d46dfed0533", 0)
    xyz = ObservationCompletionAdapter(format_mock).complete(
        inputs["partial"][0], inputs["mask"][0], seed=seed)
assert xyz.shape == (16384, 3) and xyz.dtype == np.float32
```

For actual KDE, replace only the callable with the teammate's implementation,
using observations only. Preserve Scott/fixed bandwidth policy, bounded
partial-scale covariance regularization, and explicit failure reporting from
the [KDE handoff](TEAM_COLLABORATION.md). Export actual KDE with model name `kde`,
its own version/config, `training_seed=None`, base `inference_seed=2026` and
reproducibility containing its derived object seed, NumPy/SciPy versions and
bandwidth/regularization. `stable_object_seed` preserves the existing KDE compact
JSON `[base_seed,"val",object_id,view]` hash convention. JAX and KDE are **not**
required to generate identical random numbers; each must reproduce its own
declared policy on the same objects/views.

## Canonical prediction record, version 1

Each record is `prediction.npz` containing **only `xyz`**, float32 `(16384,3)`,
and sibling `metadata.json`. Loading uses `allow_pickle=False` and verifies
file/array SHA256, shape, dtype, finite values, coordinates and canonical IDs.

| JSON field | Meaning |
|---|---|
| `schema` | `pcn_completion_prediction_v1` |
| `model.name `, `model.version` | E.g. `kde`, `pcn_cvae16k`, or future `fm_rfnet16k` |
| `model.training_seed` | Integer for trained models; JSON null for observation-only KDE |
| `inference.seed` | Base sampling seed, e.g. 2026; **not the training seed** |
| `inference.reproducibility` | RNG/key policy, derived seeds, backend versions and model settings |
| `object_id`, `view`, `split` | Exact canonical ID, integer 0, `val` |
| `coordinates` | `as_released`; no new transforms or alignment |
| `shape`, `dtype` | `[16384,3]`, `float32 ` |
| `checkpoint` | `{id,sha256}` for a model bundle; null for observation-only KDE |
| `dataset` | `cars_official_v1_native_val100_view0` |
| `xyz_sha256`, `npz_sha256` | Raw little-endian C-order float32 bytes and whole NPZ file hashes |

Directory convention, generated by the exporter:

```text
<root>/<model>/<version>/<checkpoint-id-or-observation_only>/
  train_seed_<integer-or-none>/infer_seed_<base>/val/
    02958343/<exact-object-suffix>/view_00/
      prediction.npz
      metadata.json
```

Canonical dataset ordering is given by the cohort manifest, not filesystem
iteration. Export order may differ; evaluation aligns by ID/view and reports
rows in canonical order. Each model/version/checkpoint/training/inference seed
group must have exactly 100 unique objects for a full comparison. Duplicate
samples are rejected rather than selected by GT. Prediction arrays, weights,
data and generated figures remain outside Git under ignored `runs/`/`weights/`.

## Shared evaluation, figures and downstream export

Full scoring of any method, without importing JAX:

```bash
python -m team_completion evaluate --data data/pcn/processed/cars_official_v1 --predictions runs/cvae_team_predictions --out runs/cvae_team_scores
```

The lightweight format smoke and a bounded subset evaluation are executable:

```bash
python -m team_completion mock --data data/pcn/processed/cars_official_v1 --out runs/team_format_mock --limit 1
python -m team_completion evaluate --data data/pcn/processed/cars_official_v1 --predictions runs/team_format_mock --out runs/team_format_scores --allow-subset
python -m team_completion render --data data/pcn/processed/cars_official_v1 --predictions runs/team_api_example/predictions --objects 02958343/1166b049a7230db9f50f5d46dfed0533 --out runs/team_api_example/figures
```

`--allow-subset` explicitly labels a smoke test; omit it for paper results.
Scoring always uses full GT16K. CD-L1 is half the sum of unsquared Euclidean
P→GT/GT→P means; CD-L2 squares distances. No ICP, GT-conditioned inference,
trimming, target downsampling, extra normalization or oracle sample selection
is allowed. Aggregate each object's scores equally over 100 cars. The output
CSV schema is:

```text
model,model_version,training_seed,inference_seed,object_id,view,
checkpoint_id,checkpoint_sha256,chamfer_l1,chamfer_l2,
prediction_to_target,target_to_prediction
```

JSON null training seeds are blank in CSV. `summary.json` has one equally weighted
cohort summary per model/checkpoint/seed group; `per_object.json/csv` retain rows.
Do not interpret inference seeds 2026/2027/2028 as independent trained models.

For matched figures, put the actual methods' records below one prediction root
and pass the same object list to `render`. Columns order KDE, CVAE, FM follows the
actual model names; unavailable FM is not fabricated or replaced by coarse
outputs. The eventual layout is **Partial | GT16K | KDE16K | CVAE16K |
FM+RFNet16K**. Cameras are isometric `(20,-55)`, side `(0,-90)`, top `(90,-90)`;
plot axes are `(X,Z,Y)` with Y up. All methods share symmetric native limits
including every point, marker area 0.65 and height color scale [-.2,.35]. There
is no coordinate clipping or point subsampling. Rendering changes display axes,
not exported XYZ.

For downstream rendering, use the record path returned by `export_prediction`:

```python
from team_completion.artifacts import load_prediction, export_ply
xyz, metadata = load_prediction(record)
np.save("runs/team_api_example/completed.npy", xyz, allow_pickle=False)
export_ply("runs/team_api_example/completed.ply", xyz)
```

Alternatively `python -m team_completion convert --help` exposes NPZ→NPY/PLY.
PLY is binary little-endian float XYZ with an exact vertex count and no normals,
colors or transforms. The round-trip was verified independently.

## Future FM compatibility and common failures

No FM predictor/weights are published from the incomplete RFNet. After success,
Merlin will freeze the final selected RFNet with the **exact Stage 1 checkpoint
used to generate its training cache**, Euler50, coarse 2048 and refinement ×8 to
16384. Its artifact records must identify both checkpoints/source distribution
in `checkpoint`/reproducibility metadata. The generic export/evaluation code
already accepts those records; no evaluator rewrite is needed.

| Symptom | Diagnosis/action |
|---|---|
| Missing shared weights on a fresh clone | Git has only the identity manifest. Obtain the two-file bundle; there is no release URL. |
| SHA256/tensor/graph mismatch | Recopy the exact seed 0/50K bundle; never edit metadata to force a match. |
| CVAE uses CPU unexpectedly | Default loader raises on CPU. Select a GPU before importing JAX; CPU requires explicit opt-in. |
| GPU3 occupied | Leave the active job alone; use a separate available GPU or defer inference. |
| Wrong shape/dtype/mask | Supply float32 and bool; pad without changing coordinates; True is valid. |
| Wrong IDs,view or geometry hashes | Compare the frozen manifest and prepared dataset; do not rename/resample to hide a mismatch. |
| Existing export/output directory | Choose a new output root. Successful artifacts are never overwritten. |
| Full evaluator rejects fewer than 100 objects | Finish the cohort; use `--allow-subset` only for labeled smoke tests. |
| Singular KDE covariance | Apply the teammate's declared bounded observation-only regularization and record it; do not use GT. |
| Optional GPU test skipped | Set both `CVAE16K_WEIGHTS` and `PCN_CARS_DIR`; light users need no JAX. |

Verification commands:

```bash
python -m unittest discover -s tests -p test_team_completion.py -v
CVAE16K_WEIGHTS=weights/cvae16k_seed0_u050000 PCN_CARS_DIR=data/pcn/processed/cars_official_v1 python -m unittest discover -s tests -p test_team_completion.py -v
```

The second command runs the optional audited GPU replay under the declared
CUDA/XLA environment. Maintainer checks additionally verified 3 audited objects,
a two-object batch, same-key replay, padding semantics, fresh-process loading
without dataset access, clean-checkout examples, and export→reload→shared scoring.
