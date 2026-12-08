# Observation-only Gaussian KDE16K

`kde.py` is the isolated NumPy/SciPy baseline. It imports no neural framework and fits only valid observed XYZ, using fixed Scott bandwidth and a bounded covariance ridge for degenerate observations. It always returns finite float32 `(16384,3)` in native coordinates; it neither needs nor accepts GT.

Use the existing frozen adapter and seed helper:

```python
from baselines.kde import ObservationGaussianKDE
from team_completion.adapters import ObservationCompletionAdapter
from team_completion.artifacts import stable_object_seed

kde = ObservationGaussianKDE()
predictor = ObservationCompletionAdapter(kde)
xyz = predictor.complete(partial_xyz, partial_mask,
                         seed=stable_object_seed(2026, object_id, 0))
# kde.last_metadata records covariance, Scott factor, RNG, ridge and runtime.
```

Export using `team_completion.artifacts.export_prediction`, with `model_name="kde"`, `model_version="scott_observation_v1"`, `training_seed=None`, base `inference_seed=2026`, exact object ID/view and `kde.last_metadata` in reproduction metadata. No frozen shared API/exporter/evaluator files were changed.

From the repository root, in an existing NumPy/SciPy/Matplotlib environment:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m experiments.kde_baseline.run \
  --data data/pcn/processed/cars_official_v1 --out runs/KDE16K_reproduction
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
python -m experiments.kde_baseline.render --run runs/KDE16K_reproduction
python -m unittest discover -s tests -p test_observation_kde.py -v
```

Use a fresh output directory: completed predictions are never overwritten. The server evaluation used `/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python` without installing or changing packages. GPU is unnecessary.

Completed 100-car result: mean CD-L1 **0.027625998**, CD-L2 **0.001751868**, zero numerical failures and zero regularization fallbacks. Full method, policy, per-car metrics, covariance/seed metadata and figures: [run README](../runs/CIS5180_KDE16K_20261119/README.md). The report is [here](../reports/midterm_20261120/main.pdf).

The ordinary path calls `scipy.stats.gaussian_kde(..., bw_method="scott")`: with N points, h=N^(-1/7), kernel covariance h²C. Only singular/near-singular observations use C+λI, λ=max(1e-8 λmax(C),1e-12), retaining original centers/Scott factor. All policies were fixed before validation scoring. See the [SciPy reference](https://docs.scipy.org/doc/scipy-1.17.1/reference/generated/scipy.stats.gaussian_kde.html) and the frozen [team handoff](../docs/TEAM_COLLABORATION.md).
