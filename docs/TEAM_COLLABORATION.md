# Team collaboration: KDE baseline

The task is released partial car XYZ → 16,384-point complete-size output. We share
the existing PCN Car data and exact evaluation metric. There is **no VAE task**,
new neural baseline, environment work or change to the FM architecture.

## Responsibilities

| Merlin | Teammate |
| --- | --- |
| Flow Matching model, training and research experiments | Small observation-only KDE implementation |
| Existing trained Vanilla checkpoint | Existing PCN loader; all 100 validation cars, view00 |
| Final comparison and integration | Reproducible per-object/mean metrics, several figures and a short run README |

The teammate does not need Merlin's checkpoint, JAX, Flax, CUDA or a GPU. Use an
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
`hash()`. To match the existing FM seed convention without importing JAX, base
seed 2026 uses the first four SHA256 bytes of compact JSON
`[2026,"val",canonical_object_id,0]`, interpreted as a little-endian unsigned
integer. Record the NumPy/SciPy RNG used; different model samplers need not return
identical random draws.

KDE smooths/resamples observed geometry; it has no learned semantic prior for
missing parts. Treat it as an observation-only baseline. Its measured ranking
against FM is not predetermined.

## Evaluation and deliverables

Use all **100 official validation cars, released view00**, against their complete
**16,384-point GT**, through
[`src/flow3d/evaluation/metrics.py`](../src/flow3d/evaluation/metrics.py):

- `chamfer_l1`: half the sum of mean Euclidean nearest-neighbor distances P→GT and GT→P.
- `chamfer_l2`: half the sum of the corresponding mean **squared** distances.
- `prediction_to_target` and `target_to_prediction`: both unsquared directional means.

Average per-object scores equally over the 100 cars. Keep native coordinates;
apply no ICP, GT-guided alignment, trimming, evaluation normalization or best-of-K
oracle sample selection. No official test access. The shared metric uses NumPy
and SciPy, not JAX; do not substitute the older model utility's training loss.

Deliver a small isolated KDE implementation, its run README, saved mean and
per-object scores with IDs/seeds/bandwidth settings, and a few representative
figures. Include ordinary and challenging elongated/tall cars rather than
cherry-picking. Merlin will later integrate **Partial | GT | KDE | Vanilla FM**
with matching IDs, native axis ranges, point sizes and camera angles. No new
prediction format, checkpoint loader or comparison notebook is required now.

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
