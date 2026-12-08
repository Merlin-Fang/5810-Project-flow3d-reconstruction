"""Additive KDE handoff report and five-method comparison from verified artifacts."""
import json,csv
from pathlib import Path
from team_completion.artifacts import digest,json_write
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'runs/CIS5180_KDE16K_20261119';AUD=ROOT/'runs/CIS5180_CVAE_ablations_20261119/analysis_audit_20261119'
read=lambda p:json.loads(Path(p).read_text())
s=read(OUT/'summary.json');old=read(AUD/'integrated_model_summary.json')['models']
kde=dict(model='KDE16K',n_training_seeds=0,training_seed_sample_SD_CD_L1=None,chamfer_l1=s['chamfer_l1'],chamfer_l2=s['chamfer_l2'],prediction_to_target=s['prediction_to_target'],target_to_prediction=s['target_to_prediction'],coverage_002=s['GT_coverage_002'],coverage_004=s['GT_coverage_004'],missing_coverage_002=s['missing_region_coverage_002'],lower_coverage_002=s['lower_body_coverage_002'],mean_CPU_fit_and_sampling_seconds=s['fit_and_sample_seconds'])
rows=[kde,old[0],old[2],old[1],old[3]]
json_write(OUT/'five_model_comparison.json',dict(models=rows,cohort=100,output_points=16384,reference_points=16384,
 statistical_policy='Neural n3: mean and sampleSD across independent training seeds; n1 no training-family SD; KDE no neural training,onefixed2026 draw. Do not treat inference draws/cars as independent trained models.',
 sources={'KDE':str((OUT/'summary.json').relative_to(ROOT)),'neural_models':str((AUD/'integrated_model_summary.json').relative_to(ROOT))},source_sha256={'KDE':digest(OUT/'summary.json'),'neural_models':digest(AUD/'integrated_model_summary.json')}))
fields=list(dict.fromkeys(k for r in rows for k in r))
with (OUT/'five_model_comparison.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
text=f'''# Observation-only Gaussian KDE16K: completed100-car baseline

Implemented in `baselines/kde.py`; runner `experiments/kde_baseline/run.py`. Frozen handoff, loader, exporter and evaluator are unchanged. No neural framework, GPU, neural checkpoint or training is used.

## Fixed method

For each released validation view0 scan, `ObservationCompletionAdapter` extracts only valid float32 XYZ. `scipy.stats.gaussian_kde(valid_xyz.T,bw_method="scott")` fits equal-weight Gaussian kernels at the ORIGINAL observed centers. With N valid points and3 dimensions, h=N^(-1/7); kernel covariance=h² times unbiased sample covariance. It is a full-covariance Gaussian KDE, not nearest-neighbor copying, an isotropic hand-tuned blur, a category template, or GT-fitted density.

The policy was fixed from the handoff before any validation scoring. No GT bandwidth search, alignment, rescaling, clipping, projection, trimming or best-of-K selection. Output is exactly16,384 finite float32 XYZ in native PCN coordinates. Scott's per-scan N/covariance dependence uses observations only; it is not per-car validation tuning. Reference: [SciPy gaussian_kde](https://docs.scipy.org/doc/scipy-1.17.1/reference/generated/scipy.stats.gaussian_kde.html).

## Regularization, fixed before evaluation

If N<4, covariance lambda_min<=1e-10*lambda_max, or ordinary covariance Cholesky fails, use the same equal-weight Gaussian mixture at the SAME observed centers with C_regularized=C+lambda*I, lambda=max(1e-8*lambda_max,1e-12). Retain h=N^(-1/7). There are no larger-ridge retries; a remaining failure is reported. For one/repeated identical point, C=0 and the absolute1e-12 variance floor yields a1e-6 native-unit kernel SD before Scott scaling. This small numerical floor is declared explicitly, not inferred from GT or learned from car geometry. Sampling directly draws Gaussian noise+uniform empirical centers in this fallback. It regularizes kernel covariance, without jittering/moving the observation centers. Tests cover plane, line, near-plane, repeated and single-point cases.

Actual cohort regularization usage: **{s['regularization_count']}/100**. Actual numerical failures: **0**. All100 used ordinary SciPy Gaussian KDE.

## Seeds and no-GT boundary

Base inference seed2026, training_seed=null. The frozen `stable_object_seed` returns the first4 SHA256 bytes of compact JSON `[2026,"val",canonical_object_id,0]`, little-endian uint32. Use `np.random.Generator(np.random.PCG64(derived_seed))`, passed explicitly to SciPy `resample`. Versions and covariance/Scott factor/ridge/derived seed are in every record's `metadata.json` and `prediction_receipt.json`.

The existing frozen loader verifies the100-car manifest and exports ONLY partials/masks/IDs to `inputs_without_GT.npz`. A fresh prediction process blocks every dataset/GT file open with a Python audit hook; no ML frameworks are imported. GT is opened later by the shared evaluator. All100 samples replayed bit for bit and canonical NPZ→reload was exact. Predictors receive no GT argument. No official-test data were accessed.

## Complete evaluation

Exactly100 frozen development-validation cars, view0, equal car weights,16K output versus fullGT16K, canonical shared `team_completion.evaluation.evaluate(require_full=True)` and unchanged SciPy Chamfer.

| Metric | Actual100-car result |
| --- | ---: |
| Mean CD-L1 | {s['chamfer_l1']:.12f} |
| Median CD-L1 | {s['median_CD_L1']:.12f} |
| Per-car sample SD CD-L1 (NOT training-seed SD) | {s['per_car_sample_SD_CD_L1']:.12f} |
| Mean CD-L2 | {s['chamfer_l2']:.12f} |
| Prediction→GT | {s['prediction_to_target']:.12f} |
| GT→prediction | {s['target_to_prediction']:.12f} |
| GT coverage@.02 / .04 | {100*s['GT_coverage_002']:.4f}% / {100*s['GT_coverage_004']:.4f}% |
| Missing-region coverage@.02 / .04 | {100*s['missing_region_coverage_002']:.4f}% / {100*s['missing_region_coverage_004']:.4f}% |
| Lower-body coverage@.02 / .04 | {100*s['lower_body_coverage_002']:.4f}% / {100*s['lower_body_coverage_004']:.4f}% |
| Mean covariance/KDE fit | {1000*s['fit_seconds']:.4f}ms CPU |
| Mean draw16K sampling | {1000*s['sample_seconds']:.4f}ms CPU |
| Mean complete fit+sample call | {1000*s['fit_and_sample_seconds']:.4f}ms CPU |
| Sum of100 primary fit+sample calls | {s['total_fit_and_sample_seconds']:.6f}s CPU |

CD-L1 is half the sum of directional mean Euclidean NN distances; CD-L2 uses squared distances. Coverage: GT→prediction distance<.02/.04. Missing proxy: GT farther than.03 from the actual partial; lower proxy: GT Y<=its25th percentile. No evaluation normalization. Runtime excludes loading, separate replay, export and scoring; CPU single-thread BLAS, not hardware-matched to GPU neural timings.

KDE smooths/resamples observed geometry and adds volumetric Gaussian spread; it does not learn missing-shape structure. Visuals retain its real spread/tails. It is worse than all four learned methods on meanCD here, with only40.03% missing-region coverage@.02. This is a completed observation-only baseline, not an optimized reconstruction algorithm or a general statement about all KDE choices.

## Reproduce in a fresh output directory

From repo root, using the existing light NumPy/SciPy/Matplotlib environment (the server used `/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python`, without changing/installing packages):

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
python -m experiments.kde_baseline.run --data data/pcn/processed/cars_official_v1 --out runs/KDE16K_reproduction
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \\
python -m experiments.kde_baseline.render --run runs/KDE16K_reproduction
python -m unittest discover -s tests -p test_observation_kde.py -v
```

The run command refuses an existing config/output, and the exporter refuses existing prediction records. No environment installation or GPU is needed. Exact seed replay is verified on recorded NumPy/SciPy versions, not promised across arbitrary future versions.

## Artifacts and figures

- `predictions/`:100 frozen schema-v1 `prediction.npz` (`xyz` only) + `metadata.json` records; model.name=kde,training_seed=null,inference.seed=2026.
- `predictions.npy`:100×16384×3 saved array, redundant convenience copy; canonical records remain the handoff boundary.
- `summary.json`, `per_car_metrics.csv` / `.json`: all Chamfer, directions, coverage, fallbacks and per-car timings.
- `shared_evaluation/`: exact unchanged evaluator outputs for all100.
- `prediction_receipt.json`, `config.json`: no-GT guard, versions, per-car covariance/bandwidth/seed/timing, source/cohort/input hashes, full replay/export validation.
- `five_model_comparison.csv` / `.json`: KDE +four audited neural methods, with training-seed distinctions.
- `figures/five_column_comparison.png` / `.pdf`: actual four historical cars, Partial|GT|KDE|CVAE|FM+RFNet. Split2-car sheets support readable report layout; individual full-size figures and aggregateCD-L1 PNG/PDF included.
- `figures/protocol.json`: exact IDs, cameras/native union bounds and renderer source hashes. KDE was not independently cropped/scaled. All points shown, common height colors/marker size; no alignment.
- `figures_draft_layout/`: retained initial layout draft; final figures are under`figures/`.
- `tests_final.log`:7 passing KDE tests, including moment/reference checks, padding, determinism, singularities, no file access, export/shared scoring.
- `shared_contract_tests.log`:10 passing frozen handoff tests; optional GPU replay skipped (no GPU used).
- `completion_receipt.json`: final preservation checks, once report compilation is complete.

Representative IDs (all02958343/):99`f8396813f9b4a1db40171a0815622f3f`,93`ed81be0e17b21870190e80dd9479ffb6`,79`da1219003ad3d14abecf71e2e014ff6f`,85`dfce5b313bebfba3ef8e28849949a11a`. These are unchanged historical selections, not selected using KDE error. CVAE display:seed0 selected50K; FM display:seed0 selected50K paired with its trainedRFNetseed0/120K, Euler50. Saved neural predictions are reused, without GPU inference.

The newer frozen handoff governs seed, evaluator and no-GT-bandwidth policy; the older PROJECT_PLAN suggestion to tune KDE on validation GT was deliberately not followed. Frozen API/team docs, original models/configs/checkpoints and previous experiment outputs were preserved. No training, commit or push.
'''
(OUT/'README.md').write_text(text)
print('KDE_HANDOFF_AND_COMPARISON_WRITTEN',flush=True)
if __name__=='__main__':pass
