# Observation-only KDE baseline

This small CPU baseline fits `scipy.stats.gaussian_kde` to each released partial
scan and samples 16,384 XYZ points. It uses the existing NumPy/SciPy environment;
it imports no FM model, JAX, Flax, checkpoint, or GPU code.

The fixed default is **Scott's rule**, covariance factor `N**(-1/7)` in 3D.
Kernel covariance is this factor squared times the observed sample covariance.
This differs from the earlier proposed isotropic fixed-noise implementation.
No complete target is used for density fitting or per-object bandwidth selection.
Coordinates and output units remain native.

## One-car usage

Run from the repository root after receiving Merlin's prepared train/validation
files and original manifest. Verify hashes and IDs using `data_processing/README.md`.
Do not run the legacy all-split preparation/checker or open official test data.

```python
from data_processing import PointCloudDataset
from src.flow3d.baselines import densify_kde, object_seed
from src.flow3d.evaluation.metrics import chamfer_distance

dataset = PointCloudDataset(
    "data/pcn/processed/cars_official_v1", splits=("train", "val")
)
object_id = dataset.val_ids[0]
example = dataset.example("val", object_id, view=0)
prediction, settings = densify_kde(
    example.observation, seed=object_seed(object_id), return_info=True
)
record = {
    "object_id": object_id, "view": 0, "base_seed": 2026,
    "settings": settings,
    "raw": chamfer_distance(example.observation, example.target),
    "kde": chamfer_distance(prediction, example.target),
}
print(record)
```

Use the unpadded observation directly. Output is float64 `[16384,3]`. The default
object seed is the first four SHA256 bytes of compact JSON
`[2026,"val",canonical_object_id,0]`, interpreted little-endian. Sampling uses
NumPy PCG64 with two `SeedSequence.spawn` children: jitter and sampling. Record
the returned settings and library versions for reproducibility.

## Singular observations

Covariance is considered near-singular when its smallest eigenvalue is at most
`1e-10` times its largest. Retry with Gaussian jitter standard deviation equal
to `1e-6`, `1e-5`, `1e-4`, then `1e-3` times the partial scan's RMS radius. Each
retry uses the original points and the same seeded jitter draw. Jitter affects
only a private fitting copy and is bounded at 0.1% of the scan radius.

Returned settings record the applied jitter and kernel covariance. Zero-extent
scans, fewer than four points, and unrecoverable covariance raise an explicit
error. Record failures by object ID and investigate them; do not silently drop
objects or use GT to repair scans. Gaussian samples are not clipped to a GT box.

## Verification and remaining evaluation

```bash
python -B -m unittest discover -s tests -p test_kde.py -v
```

These tests use synthetic fixtures only. They verify SciPy equivalence, Scott's
factor, output shape, finite values, seed reproducibility, input preservation,
bounded singular-scan handling, and compatibility with the shared metric.

Real-data results are pending. Evaluate all 100 validation cars at view00 and
average per-object scores equally. Save IDs, seeds, settings, both directional
distances and Chamfer L1/L2 under ignored `runs/`. Do not align, normalize, trim,
or select best-of-K samples. Include representative ordinary and elongated/tall
cars in figures. Merlin handles FM comparison/integration; a full evaluation
runner and figures are the next step after this initial implementation.
