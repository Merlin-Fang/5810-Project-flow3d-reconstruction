# Observation-only Gaussian KDE

The KDE baseline uses the visible XYZ values as Gaussian centers. The reference policy `scott_observation_v1` uses Scott bandwidth `h = N^(-1/7)` with full covariance and draws 16,384 samples. It adds a bounded diagonal ridge only when the observed covariance is singular or nearly singular. Fitting and generation use only valid observations and an explicit seed.

Use the [CPU inference example](../docs/MODEL_INFERENCE_API.md#cpu-kde) or the [benchmark runner](../experiments/kde_baseline/run.py). The evaluation stage compares saved predictions against complete ground truth on the frozen development cohort. [KDE per-car metrics](../runs/CIS5180_KDE16K_20261119/per_car_metrics.csv) · [Benchmark protocol](../docs/REPRODUCIBILITY.md#data-and-metric)
