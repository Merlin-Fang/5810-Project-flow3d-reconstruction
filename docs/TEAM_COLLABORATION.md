# Team collaboration: KDE, CVAE and FM completion

The task is released partial car XYZ → 16,384-point completion. The primary team
comparison is **observation-only KDE | completed PCN-CVAE16K | FM2048 + PDR-style
RFNet16K when training finishes**. We share the PCN Car data, exact evaluation
metric and a lightweight prediction artifact contract. The KDE teammate's task
remains an isolated observation-only implementation; no neural training or
research-environment work is required.

The authoritative, executable handoff is
[MODEL_INFERENCE_API.md](MODEL_INFERENCE_API.md). It includes the real frozen
CVAE loader, shared weights location/checksum, prediction export, full 100-car
scoring, matched figures and downstream NPY/PLY export.

## Responsibilities

| Merlin | Teammate |
| --- | --- |
| Flow Matching/CVAE training, frozen CVAE inference and integration | Small observation-only KDE implementation |
| Selected CVAE seed 0/50K bundle; final paired FM/RFNet after completion | Existing PCN loader; all 100 validation cars, view 0 |
| Final comparison and integration | Reproducible per-object/mean metrics, several figures and a short run README |

The KDE teammate does not need Merlin's checkpoint, JAX, Flax, CUDA or a GPU. Use an
existing Python environment with ordinary NumPy/SciPy and Matplotlib for figures.
Do not modify the working `flax-nnx` environment or install anything into it.
There is no need to understand or rerun E1/E2/E3/E4/E4b.

## Start with the same data

Follow the [dataset guide](../data_processing/README.md). Obtain the PCN archive
manually from the linked source only if needed; `download_data.py` expects a local
ZIP and its legacy preparation reads all splits. **For this handoff, request
Merlin's prepared `cars_official_v1` train/validation files and manifest**, not test
geometry. Agree on the ID lists, array hashes and canonical pair order described
there before measuring results.

The shared data commit includes explicit train/validation-only loading. Keep
`splits=("train", "val")` when constructing the dataset; the historical default
loads all splits. KDE can consume the unpadded
`dataset.example("val", object_id, view=0).observation` directly, without FM code
or configs. Complete GT is only for evaluation. Train/validation objects must
remain disjoint. The dataset guide explains `--skip-check` for full-release
preparation; that flag does not make preparation train/validation-only.

## KDE requirements

Fit an ordinary three-dimensional KDE **only to the released observed partial
XYZ** for each object. `scipy.stats.gaussian_kde` is a suitable starting point;
it accepts samples as `[3,N]`, so the loader's `[N,3]` array is transposed at that
API boundary. This is not a coordinate transform.

Use a fixed, documented bandwidth policy, such as Scott's rule, and record it.
Do not use complete GT to fit the density or select instance-specific parameters
at validation time. Handle singular/near-singular covariance explicitly: choose
a small, bounded, reproducible regularization/jitter policy using only partial
scan scale, record it, and report failures rather than silently using GT or
replacing the observation. Do not modify the shared data loader.

Generate **exactly `[16384,3]` finite XYZ points in native coordinates**. Record a
fixed base seed and deterministic per-object seeds; do not use Python's randomized
`hash()`. KDE can retain the established `object_hash_v1` convention without JAX: base
seed 2026 uses the first four SHA256 bytes of compact JSON
`[2026,"val",canonical_object_id,0]`, interpreted as a little-endian unsigned
integer. `team_completion.artifacts.stable_object_seed` implements this exactly.
Record the NumPy/SciPy RNG used. The frozen CVAE's audited fold-in key policy is
documented separately; different backends need reproducibility, not identical
random draws. Keep inference seed 2026 distinct from a model's training seed;
observation-only KDE uses `training_seed=None`.

KDE smooths/resamples observed geometry; it has no learned semantic prior for
missing parts. Treat it as an observation-only baseline. Its measured ranking
against FM is not predetermined.

## Evaluation and deliverables

Use all **100 official validation cars, released view 0**, against their complete
**16,384-point GT**, through
[`src/flow3d/evaluation/metrics.py`](../src/flow3d/evaluation/metrics.py):

- `chamfer_l1`: half the sum of mean Euclidean nearest-neighbor distances P→GT and GT→P.
- `chamfer_l2`: half the sum of the corresponding mean **squared** distances.
- `prediction_to_target` and `target_to_prediction`: both unsquared directional means.

Average per-object scores equally over the 100 cars. Keep native coordinates;
apply no ICP, GT-guided alignment, trimming, evaluation normalization or best-of-K
oracle sample selection. No official test access. The shared metric uses NumPy
and SciPy, not JAX; do not substitute the older model utility's training loss.

Deliver a small isolated KDE implementation, its run README, canonical prediction
records and saved mean/per-object scores with IDs/seeds/bandwidth settings.
Include ordinary and challenging elongated/tall cars rather than cherry-picking.
Merlin will integrate **Partial | GT16K | KDE16K | CVAE16K | FM+RFNet16K** with
matching IDs, native axis ranges, point sizes and cameras. The final FM output
must come from the completed, correctly paired pipeline; no incomplete refiner,
coarse-only or historical Vanilla output is silently substituted. Historical
Vanilla FM remains contextual evidence rather than the current three-method
handoff target.

## Shared Inference and Prediction Handoff for KDE, CVAE and FM

Follow [the canonical API guide](MODEL_INFERENCE_API.md) and its checked-in
[100-car ordered cohort manifest](../team_completion/data/pcn_cars_development_v1.json).
The KDE teammate only needs to:

1. Implement the observation-only KDE using valid partial XYZ; ignore padding.
2. Return exactly finite float32 `(16384,3)` in native coordinates.
3. Export through `team_completion.artifacts.export_prediction`, with model
   name `kde`, a version, `training_seed=None`, the base inference seed, exact
   object ID/view, and bandwidth/regularization/RNG reproduction metadata.
4. Run the shared NumPy/SciPy evaluator; preserve per-object CSV/JSON and the
   equally weighted100-car means. A subset smoke test is labeled explicitly.
5. Keep their implementation/tests independently reproducible in their own
   branch, without altering shared loaders, CVAE/FM code or the active GPU3 job.

`ObservationCompletionAdapter` is a thin optional wrapper for the teammate's
existing valid-point callable. It does not prescribe or replace their KDE.
The guide includes a clearly labeled NumPy-only **format mock**, not a claimed
KDE result. KDE needs no neural checkpoint or ML-framework import. Prediction
interchange is one `prediction.npz` (`xyz` only) plus `metadata.json`; use the
shared exporter/schema instead of inventing a competing format.

CVAE users can start at [CVAE16K_TEAM_USAGE.md](CVAE16K_TEAM_USAGE.md). The bundle
is on the lab shared filesystem, with identity metadata in Git; an off-server
fresh clone needs to obtain that bundle before neural inference. This does not
block KDE implementation, export, evaluation or visualization.

## Git workflow

Access to the shared GitHub repository is required. These are teammate workflow
instructions, not commands executed by this documentation cleanup:

```bash
git clone https://github.com/Merlin-Fang/5810-Project-flow3d-reconstruction.git
cd 5810-Project-flow3d-reconstruction
git pull --ff-only
git switch -c kde-baseline
# Implement only the isolated KDE baseline and its small tests/run README.
# Stage the exact KDE source, test and README paths with git add --.
git diff --cached
# After reviewing exactly those staged files:
git commit -m "Add observation-only KDE baseline"
git push -u origin kde-baseline
```

Open a small PR from `kde-baseline` for Merlin's review. Do not force-push or
rewrite shared history. Do not modify existing FM models, training scripts,
research configs or historical results. Commit only the intended KDE source,
tests and documentation; never datasets, archives, predictions, caches,
checkpoints or logs. Keep generated outputs under ignored `runs/` and data under
`data/`; verify intended artifacts with `git check-ignore` and inspect
`git status --short` before committing. Do not use `git add .` or `git add -A`.
