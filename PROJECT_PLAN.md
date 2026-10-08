# CIS 5810 Project Plan: Sparse 3D Point-Cloud Enhancement

## 0. What this repository is trying to do

This is a **class project**, so the first goal is to build a clean end-to-end system that works and can be evaluated reliably. We are not trying to beat the state of the art.

The project studies the following problem:

> Given a sparse / noisy / non-uniform 3D point cloud, can a learned model reconstruct a denser point distribution that better represents the same underlying surface?

The intended motivating application is **few-view 3D reconstruction**:

```text
a few RGB images
        |
        v
SfM / MVS reconstruction
        |
        v
sparse, uneven, noisy point cloud
        |
        v
our enhancement model
        |
        v
denser / cleaner point cloud
        |
        v
3D metrics + downstream geometric rendering
```

The current Flow Matching model is already present under `models/`.  
**Do not redesign or replace it as the first task.** Inspect its current interface and build the data/evaluation pipeline around it.

---

# 1. Scope

## Main task

We want to learn

$$
X_{\mathrm{obs}} \rightarrow X_{\mathrm{dense}},
$$

where:

- $X_{\mathrm{obs}}$: sparse / noisy observation of a 3D surface;
- $X_{\mathrm{dense}}$: predicted dense point cloud;
- $X_{\mathrm{GT}}$: dense ground-truth surface point cloud.

The important conceptual restriction is:

> We mainly care about **densifying and denoising geometry that already has some support**, rather than guessing arbitrary completely unseen geometry.

For the first implementation, however, it is fine to borrow standard point-cloud upsampling/completion datasets and pipelines so that we can get a working benchmark quickly.

---

# 2. Reference papers

These papers are useful mainly as references for **problem setup, datasets, preprocessing, baselines, and evaluation**.

## PCN — Point Completion Network

**Paper:**  
https://arxiv.org/abs/1808.00671

**Project page:**  
https://www.cs.cmu.edu/~wyuan1/pcn/

**Code / dataset instructions:**  
https://github.com/wentaoyuan/pcn

PCN takes a partial point cloud and predicts a dense complete point cloud. It is more aggressive than our final intended task because it also fills fully unseen regions, but its data pipeline is very useful:

```text
ShapeNet CAD model
      |
      +--> sample dense surface -> ground truth
      |
      +--> render depth from camera -> partial observation
```

The official PCN data commonly uses:

$$
N_{\mathrm{input}} = 2048,
\qquad
N_{\mathrm{GT}} = 16384.
$$

For a first class-project implementation, this is a very convenient scale to copy.

---

## PU-Net — Point Cloud Upsampling Network

**Paper:**  
https://openaccess.thecvf.com/content_cvpr_2018/html/Yu_PU-Net_Point_Cloud_CVPR_2018_paper.html

PU-Net is closer to our densification goal:

```text
sparse points
    ->
learned upsampling
    ->
dense points on the same surface
```

Important idea for us:

- input is a sparse point set;
- output is denser;
- evaluation measures how close the generated points are to the underlying surface and how uniformly the surface is covered.

We do **not** need to reproduce PU-Net initially.

---

## EC-Net — Edge-aware Point Set Consolidation

**Paper:**  
https://openaccess.thecvf.com/content_ECCV_2018/html/Lequan_Yu_EC-Net_an_Edge-aware_ECCV_2018_paper.html

**Code:**  
https://github.com/yulequan/EC-Net

EC-Net is especially relevant conceptually because it explicitly starts from point clouds that are:

- sparse;
- irregular;
- noisy.

Its goal is to consolidate them into a better surface representation.

Again, we do **not** need to reproduce this model first.

---

## PUFM — Flow Matching for Point-Cloud Upsampling

**Official AAAI paper:**  
https://ojs.aaai.org/index.php/AAAI/article/view/37685

**Code:**  
https://github.com/Holmes-Alan/PUFM

This is useful as a later reference because it also applies Flow Matching to point-cloud upsampling.

Our current model architecture is already implemented and is different, so the immediate goal is **not** to reproduce PUFM. Use this paper mainly for:

- evaluation conventions;
- dataset conventions;
- possible comparisons later if time permits.

---

# 3. Datasets

## Recommended starting point: PCN / ShapeNet data

### ShapeNet

Official site:

https://shapenet.org/

ShapeNetCore contains aligned CAD models across many object categories.

For this project, we should **start with one category only** to keep training fast and debugging manageable.

Recommended first categories:

- car;
- airplane;
- chair.

Car may be especially convenient because PCN provides a car-only training subset.

---

## PCN prepared dataset

Official instructions and download links are in:

https://github.com/wentaoyuan/pcn

The original repository provides:

- training data;
- validation data;
- test data;
- complete ShapeNet point clouds;
- partial point clouds generated from depth images.

The original PCN repository notes:

- all 8 categories: about 49 GB;
- car-only training data: about 9 GB.

### Recommendation

For the first experiment:

> Use the **car-only PCN/ShapeNet subset** if it is easy to download and parse.

If parsing the original LMDB format becomes annoying, use ShapeNet meshes directly and write a lightweight preprocessing pipeline.

---

# 4. First dataset version: keep it simple

The fastest useful dataset pair is:

$$
(X_{\mathrm{obs}}, X_{\mathrm{GT}}).
$$

For each complete ground-truth point cloud:

$$
X_{\mathrm{GT}} \in \mathbb{R}^{N_{\mathrm{GT}}\times 3},
$$

construct a sparse observation.

## Version A: simplest debug dataset

Randomly sample:

$$
N_{\mathrm{obs}} = 2048
$$

points from the dense cloud, then optionally add Gaussian noise:

$$
X_{\mathrm{obs}}
=
\operatorname{Subsample}(X_{\mathrm{GT}})
+
\epsilon,
$$

with

$$
\epsilon \sim \mathcal{N}(0,\sigma^2 I).
$$

Suggested first sizes:

$$
N_{\mathrm{obs}} = 2048,
\qquad
N_{\mathrm{GT}} = 16384.
$$

This dataset is **not intended to be our final realistic MVS simulation**. It is only the first milestone so we can verify:

- data loading;
- model forward pass;
- training;
- sampling;
- metrics;
- plotting;
- baselines.

---

# 5. Second dataset version: view-based sparse observations

Once the simple pipeline works, make the data more realistic.

Use a virtual camera and produce partial observations from a dense object.

Conceptually:

```text
dense ShapeNet object
      |
      v
choose virtual camera
      |
      v
visible surface only
      |
      v
subsample + noise
      |
      v
X_obs
```

This can be implemented either by:

1. using PCN's provided partial views; or
2. rendering depth maps from ShapeNet meshes ourselves.

This version creates spatially structured sparsity rather than uniformly deleting points.

---

# 6. Third dataset version: approximate few-view MVS

This is the intended final data direction if time allows.

Place several virtual cameras:

$$
C_1,\dots,C_K.
$$

For every surface point $x$, define its view support:

$$
s(x)
=
\#\{C_i \text{ that can observe } x\}.
$$

Then make sparsity/noise depend on support.

For example:

```text
high support  -> high retention, low noise
medium support -> medium retention, medium noise
low support -> low retention, higher noise
```

Conceptually:

$$
P(\text{retain }x \mid s(x)=3)
>
P(\text{retain }x \mid s(x)=2)
>
P(\text{retain }x \mid s(x)=1).
$$

Optional additions:

- larger noise in weakly supported regions;
- contiguous holes;
- a small percentage of outliers;
- stronger degradation at grazing viewing angles.

This is meant to approximate the behavior of few-view MVS, where reconstruction quality is non-uniform across the surface.

COLMAP reference:

https://colmap.github.io/

COLMAP documentation explains the standard pipeline:

```text
SfM
 ->
camera poses + sparse geometry
 ->
MVS depth / normal estimation
 ->
depth-map fusion
 ->
dense point cloud
```

---

# 7. Data split

Split by **object identity**, not by generated observation.

Bad:

```text
car A, view 1 -> train
car A, view 2 -> test
```

Good:

```text
car A -> train only
car B -> train only
car C -> validation only
car D -> test only
```

Use the dataset's official split if available.

Otherwise use something like:

```text
70% train
15% validation
15% test
```

For evaluation, keep corruption seeds fixed.

---

# 8. Normalization

All objects should use a consistent coordinate normalization before entering any method.

Suggested:

1. center the point cloud at the origin;
2. scale it to a fixed bounding-box size or unit sphere.

For the first version, keep the dataset's canonical orientation.

Do not add arbitrary 3D rotation augmentation until the basic experiment works.

---

# 9. Methods to compare

Keep the first comparison intentionally simple.

## Baseline 0 — Raw observation

Do nothing.

```text
prediction = X_obs
```

Because it contains fewer points than the GT, metrics must be chosen carefully, but this is still useful as the absolute baseline.

For rendering experiments it is especially meaningful: render the sparse observation directly and measure holes / coverage.

---

## Baseline 1 — KDE

Fit a Kernel Density Estimate to the observed points and sample more points.

Conceptually:

$$
\hat p(x)
=
\frac{1}{N h^3}
\sum_i
K\left(\frac{x-x_i}{h}\right).
$$

Then sample:

$$
N_{\mathrm{GT}}
$$

points from the KDE so output size matches the learned model.

Tune the bandwidth $h$ on validation data.

KDE is a useful baseline because:

- it is easy;
- it densifies locally;
- it has no learned shape prior.

A practical implementation can use a Gaussian kernel around each observed point instead of an expensive full density estimator.

---

## Proposed model — Existing Flow Matching model

The model is already in `models/`.

Codex should inspect the current code and determine the exact input/output interface.

The rest of the repository should adapt to the model, rather than immediately rewriting it.

Expected conceptual interface:

```python
pred_points = model.sample(obs_points, ...)
```

or equivalent.

The exact architecture is intentionally not specified here.

---

## Optional baseline — simple VAE

Only do this **after** raw + KDE + Flow are working.

Possible structure:

```text
X_obs
  ->
point-cloud encoder
  ->
latent z
  ->
point-cloud decoder
  ->
X_pred
```

This gives a simple learned generative baseline.

Do not spend time making it sophisticated.

---

## Optional baseline — deterministic encoder/decoder

Also optional.

Use:

```text
X_obs
  ->
encoder
  ->
dense point decoder
```

This would tell us whether Flow Matching itself is helping or whether any learned decoder is sufficient.

Again, this is secondary to getting the basic project finished.

---

# 10. Primary 3D metrics

## Chamfer Distance

Main metric:

$$
d_{\mathrm{CD}}(X,Y)
=
\frac{1}{|X|}
\sum_{x\in X}
\min_{y\in Y}
\|x-y\|_2^2
+
\frac{1}{|Y|}
\sum_{y\in Y}
\min_{x\in X}
\|y-x\|_2^2.
$$

Report the two terms separately if convenient.

### Predicted-to-GT distance

Measures whether generated points lie near the real surface:

$$
E_{\mathrm{pred}\rightarrow\mathrm{GT}}
=
\frac{1}{|\hat X|}
\sum_{\hat x\in\hat X}
\min_{x\in X_{\mathrm{GT}}}
\|\hat x-x\|.
$$

### GT-to-predicted distance

Measures coverage:

$$
E_{\mathrm{GT}\rightarrow\mathrm{pred}}
=
\frac{1}{|X_{\mathrm{GT}}|}
\sum_{x\in X_{\mathrm{GT}}}
\min_{\hat x\in\hat X}
\|x-\hat x\|.
$$

The second term is especially important for this project because we want to know whether the dense output actually covers the underlying surface.

---

## Optional metric — F-score

For a threshold $\tau$, compute precision and recall based on nearest-neighbor distance and report:

$$
F_1(\tau)
=
\frac{2PR}{P+R}.
$$

This is optional for the first milestone.

---

## Do not use pointwise MSE

Output points do not have a fixed one-to-one correspondence with ground-truth points.

Do not evaluate with:

```python
((pred - gt) ** 2).mean()
```

unless an explicit correspondence exists.

---

## Do not use KL directly on point sets

KL divergence requires probability density estimates.

For this project, use:

- Chamfer;
- coverage;
- F-score;

instead.

---

# 11. Qualitative evaluation

For every evaluation object, save side-by-side point-cloud visualizations:

```text
Ground Truth | Sparse Observation | KDE | Flow
```

Use the same:

- camera;
- point size;
- axis range;
- normalization.

This is important for the class presentation.

Suggested saved structure:

```text
outputs/
  run_name/
    visualizations/
      sample_000.png
      sample_001.png
      ...
```

---

# 12. Downstream task: geometric novel-view rendering

After the basic 3D experiment works, add one downstream demonstration.

We do **not** need photorealistic RGB rendering.

Render:

- depth map; and/or
- binary silhouette.

For a fixed target camera:

```text
X_obs   -> render
X_KDE   -> render
X_Flow  -> render
X_GT    -> render
```

Then compare all outputs against the GT render.

---

# 13. Downstream metrics

## Render coverage

How much of the GT-visible object region contains valid predicted geometry?

Higher is better.

---

## Depth RMSE

Compare predicted depth and GT depth:

$$
\operatorname{RMSE}
=
\sqrt{
\frac{1}{N}
\sum_p
(D_{\mathrm{pred}}(p)-D_{\mathrm{GT}}(p))^2
}.
$$

---

## Silhouette IoU

$$
\operatorname{IoU}
=
\frac{|S_{\mathrm{pred}}\cap S_{\mathrm{GT}}|}
{|S_{\mathrm{pred}}\cup S_{\mathrm{GT}}|}.
$$

This gives an intuitive downstream result for the presentation.

---

# 14. Initial experimental table

The first meaningful table should be very simple.

| Method | Chamfer ↓ | Pred→GT ↓ | GT→Pred ↓ |
|---|---:|---:|---:|
| Raw observation | | | |
| KDE | | | |
| Flow Matching | | | |

Later:

| Method | Depth RMSE ↓ | Render Coverage ↑ | Silhouette IoU ↑ |
|---|---:|---:|---:|
| Raw observation | | | |
| KDE | | | |
| Flow Matching | | | |

If time allows, add:

- VAE;
- deterministic neural decoder.

---

# 15. Suggested repository structure

Do not reorganize existing working model code unnecessarily.

A reasonable structure is:

```text
repo/
├── README.md
├── PROJECT_PLAN.md
├── requirements.txt
│
├── models/
│   ├── ... existing Flow Matching files ...
│   └── ...
│
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   ├── normalize.py
│   │   ├── corrupt.py
│   │   └── cameras.py
│   │
│   ├── baselines/
│   │   ├── raw.py
│   │   └── kde.py
│   │
│   ├── eval/
│   │   ├── chamfer.py
│   │   ├── metrics.py
│   │   └── rendering.py
│   │
│   └── visualization/
│       └── pointcloud.py
│
├── scripts/
│   ├── prepare_data.py
│   ├── train_flow.py
│   ├── evaluate.py
│   └── render_results.py
│
├── configs/
│   ├── data.yaml
│   └── experiment.yaml
│
└── outputs/
```

Adapt this to the existing repository rather than forcing a rewrite.

---

# 16. Suggested implementation order

## Milestone 1 — inspect existing model

Before changing anything:

- inspect every file in `models/`;
- determine expected tensor shapes;
- determine conditioning format;
- determine training interface;
- determine sampling interface;
- identify dependencies;
- write down the minimum adapter needed for point clouds.

Do **not** refactor the model at this stage.

---

## Milestone 2 — load one dataset category

Goal:

```text
load one object
 ->
get X_GT
 ->
plot it
```

Pick one category only.

Recommended first attempt:

```text
car
```

---

## Milestone 3 — generate simple observations

Implement:

```text
X_GT
 ->
random sample 2048 points
 ->
optional Gaussian noise
 ->
X_obs
```

Save several visual examples.

---

## Milestone 4 — evaluation code

Implement before model training:

- Chamfer;
- pred-to-GT;
- GT-to-pred;
- visualization.

Test them on known cases:

```text
GT vs GT -> near zero
GT vs noisy GT -> larger
sparse GT vs GT -> worse coverage
```

---

## Milestone 5 — raw + KDE baseline

Implement raw and KDE.

Make sure KDE produces exactly the same number of output points as the learned model.

Produce the first benchmark table before training Flow.

---

## Milestone 6 — connect existing Flow model

Write the minimum adapter necessary to train/sample the existing model using:

```text
X_obs -> X_GT
```

Do not change the rest of the model unless required.

---

## Milestone 7 — train a tiny experiment first

Before full training:

- use a tiny dataset;
- overfit a few objects;
- verify loss decreases;
- visually inspect samples;
- verify outputs have correct shape.

Only then launch a larger run.

---

## Milestone 8 — proper train / validation / test run

Train on one category.

Save:

- checkpoint;
- config;
- seed;
- train/val curves;
- final evaluation metrics.

---

## Milestone 9 — view-based observations

Replace random subsampling with either:

- PCN partial views; or
- our own virtual-camera observations.

Repeat the same benchmark.

---

## Milestone 10 — MVS-like corruption

Only if time permits.

Add:

- support-dependent sparsity;
- noise;
- holes;
- outliers.

This moves the project closer to the motivating few-view reconstruction problem.

---

## Milestone 11 — downstream rendering

Add depth/silhouette rendering and the corresponding metrics.

This is useful for the final presentation but should not block the core 3D evaluation.

---

# 17. Minimum viable final project

If time becomes tight, the project is still valid if we finish only:

```text
PCN / ShapeNet dense GT
       |
       v
synthetic sparse/noisy observations
       |
       +---------> Raw
       |
       +---------> KDE
       |
       +---------> Existing Flow Matching model
                       |
                       v
             dense reconstructed point cloud
```

and report:

- Chamfer;
- coverage;
- visual examples;
- performance vs different sparsity/noise levels.

That is already enough for a coherent class project.

---

# 18. Experiments worth doing

## Experiment A — sparsity

Vary number of observed points:

$$
N_{\mathrm{obs}}
\in
\{256, 512, 1024, 2048, 4096\}.
$$

Plot:

```text
Chamfer vs number of observed points
```

for:

- Raw;
- KDE;
- Flow.

---

## Experiment B — noise

Vary:

$$
\sigma.
$$

Plot:

```text
Chamfer vs Gaussian noise level
```

This tests robustness.

---

## Experiment C — upsampling ratio

If practical, vary:

$$
r
=
\frac{N_{\mathrm{output}}}{N_{\mathrm{input}}}.
$$

For example:

$$
r \in \{2,4,8\}.
$$

---

## Experiment D — view-based partiality

Later, compare performance as input views become more limited.

This is closest to the original few-image motivation.

---

# 19. What Codex should do first

Recommended first request to Codex:

> Inspect the existing repository without changing the model implementation. Determine how the files under `models/` are intended to train and sample. Then build the smallest possible data/evaluation pipeline around the existing model for a point-cloud task. Start with one ShapeNet/PCN category, use dense GT point clouds, generate 2048-point sparse observations by random subsampling, and implement Chamfer plus raw and KDE baselines. Keep components modular so we can later replace random subsampling with view-based/MVS-like corruption.

That should be the immediate engineering target.

---

# 20. Useful links

## Data

**ShapeNet**  
https://shapenet.org/

**PCN project page**  
https://www.cs.cmu.edu/~wyuan1/pcn/

**PCN repository / dataset instructions**  
https://github.com/wentaoyuan/pcn

---

## Reconstruction motivation

**COLMAP**  
https://colmap.github.io/

---

## Reference papers

**PCN: Point Completion Network**  
https://arxiv.org/abs/1808.00671

**PU-Net: Point Cloud Upsampling Network**  
https://openaccess.thecvf.com/content_cvpr_2018/html/Yu_PU-Net_Point_Cloud_CVPR_2018_paper.html

**EC-Net: an Edge-aware Point Set Consolidation Network**  
https://openaccess.thecvf.com/content_ECCV_2018/html/Lequan_Yu_EC-Net_an_Edge-aware_ECCV_2018_paper.html

**EC-Net code**  
https://github.com/yulequan/EC-Net

**PUFM: Efficient Point Cloud Upsampling via Flow Matching**  
https://ojs.aaai.org/index.php/AAAI/article/view/37685

**PUFM code**  
https://github.com/Holmes-Alan/PUFM

---

# 21. One-sentence summary

> Start simple: use a standard dense ShapeNet/PCN point cloud as ground truth, synthetically degrade it into a sparse/noisy observation, compare Raw vs KDE vs the existing Flow Matching model using Chamfer/coverage, and only after that works add more realistic view-based/MVS-style corruption and downstream rendering.
