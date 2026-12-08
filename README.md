# Generative 3D Point Cloud Completion

**From Partial Observations to Complete Vehicle Geometry**

## Overview

A partial scan records what a sensor can see, often leaving the back, underside, or entire side of a vehicle unobserved. Point-cloud completion estimates a dense three-dimensional point set from this incomplete evidence. We study how much can be recovered by spreading points around visible surfaces, what a learned vehicle prior adds, and how the resulting approaches trade off geometric accuracy, coverage, and inference cost.

We compare five methods on the same synthetic development benchmark and apply three of them to partials prepared from real photographs. The synthetic benchmark provides complete ground truth and controlled comparisons. The photographs test how the frozen models behave when the shape, viewpoint, and measurement process differ from the training data.

![Two routes from synthetic or photographic observations to vehicle completion](assets/pipeline.svg)

## Dataset and problem formulation

We use the official Cars category of the PCN benchmark, derived from ShapeNet [1, 2]. The training split has **5,677 cars with eight released partial views each**, for 45,416 training pairs. Complete targets contain **16,384 XYZ points**. The partial is a variable-length set of up to 2,048 observed points. Learned models take a padded array and a boolean validity mask. The mask prevents padding from acting as measured geometry. All synthetic comparisons preserve the native dataset coordinates.

The common development-validation cohort consists of 100 cars, each evaluated using released view 00. For prediction $P$ and complete target $G$, CD-L1 is half the sum of the two directional means of Euclidean nearest-neighbor distance. Prediction-to-target measures how close generated points lie to the reference surface, while target-to-prediction reflects how well the prediction covers the reference. Each object contributes equally. Evaluation uses one prediction per input, with no alignment, trimming, or best-of-$K$ selection. [Dataset setup](data_processing/README.md) · [Evaluation protocol](docs/REPRODUCIBILITY.md#data-and-metric)

## Methodology

**Observation-only Gaussian KDE.** Valid observed points serve as centers of an equally weighted Gaussian mixture. The kernel covariance follows Scott's three-dimensional bandwidth rule with the full observation covariance and a small diagonal correction when the covariance is nearly singular [3]. We draw 16,384 points from that mixture. This baseline measures what densification around a visible surface can recover using only the observation.

**Vanilla Flow Matching.** An encoder conditions a velocity field on the partial observation. During training, the model regresses interpolation velocities from Gaussian noise to complete target clouds, following flow matching [4]. At inference, explicit Euler integration evolves a 16,384-point Gaussian sample directly to a completion. This single-stage model provides the comparison for coarse generation followed by refinement.

**PCN-CVAE.** A masked point encoder produces a 1,024-dimensional condition $c$. A learned conditional prior $p(z\mid c)$ models a 64-dimensional Gaussian latent. A second encoder observes the complete target only during training and parameterizes the posterior $q(z\mid c,G)$. The decoder concatenates $c$ and $z$, predicts 1,024 coarse centers, and folds a local $4\times4$ grid about each center. This creates 16 children per center and a total of 16,384 points. Training minimizes the sum of coarse and dense CD-L1 and an annealed KL penalty from the posterior toward the prior. Inference draws from the prior. The folding geometry follows PCN [1], and the conditional latent and training posterior are our adaptation of the CVAE formulation [5].

![PCN-CVAE prior, training posterior, and coarse-to-dense folding decoder](assets/cvae_architecture.svg)

**Deterministic PCN.** The control keeps the masked encoder and coarse-to-dense folding architecture. It replaces the sampled latent with a learned 64-dimensional feature of the observation. The decoder uses the same coarse and dense reconstruction losses. This control helps assess the contribution of stochastic latent modeling beyond PCN-style geometric decoding.

**Conditional FM2048 + RFNet16K.** The partial encoder uses Transolver-style slicing attention [6], averaging the resulting tokens to condition a velocity field. Training pairs Gaussian points $x_0$ with randomly permuted 2,048-point targets $x_1$. At interpolation point $x_t=(1-t)x_0+t x_1$, the network regresses the velocity $x_1-x_0$ with mean squared error. At inference, 50 Euler steps generate a 2,048-point coarse shape.

The second stage is our JAX adaptation of a PDR-style refiner [7]. It builds separate farthest-point-sampled hierarchies for the generated and observed clouds, exchanges features through local geometric attention, and propagates them to the coarse points. A displacement head corrects each parent and produces eight children, yielding 16,384 points. The refiner was trained on generated coarse clouds from the selected first stage, so the two checkpoints form a specific inference pair.

![FM2048 conditional velocity field and RFNet geometric refinement](assets/fm_rfnet_architecture.svg)

## Experimental results

| Method | CD-L1 × 1,000 ↓ | Training runs |
| --- | ---: | ---: |
| KDE | 27.626 | — |
| Vanilla FM | 12.795 | 1 |
| PCN-CVAE | 9.884 ± 0.021 | 3 |
| Deterministic PCN | 8.958 ± 0.010 | 3 |
| FM + RFNet | **8.700** | 1 |

The ± values are sample standard deviations across independent training-run means. The 100-car cohort was used for model selection. FM + RFNet achieved the lowest mean CD-L1 here, with a smaller gain over deterministic PCN than over either Vanilla FM or CVAE. Deterministic PCN had stronger missing-region coverage at the reported threshold, **94.42% versus 92.51%** for FM + RFNet. This metric takes reference points more than 0.03 native units from the partial and measures the fraction within 0.02 units of a prediction. Directional distances and coverage give more context than the aggregate ranking alone.

![Five-method development benchmark in native-coordinate CD-L1](assets/cd_l1.png)

| Computational cost and accuracy | PCN-CVAE | FM + RFNet |
| --- | ---: | ---: |
| Mean CD-L1 × 1,000 | 9.884 | 8.700 |
| Inference-active parameters | 7.255M | 9.990M |
| Warm batch-one inference | 2.98 ms | 155.12 ms |
| Recorded training time | ≈50 min active per seed | ≈20 h for the complete route |

Warm inference on the RTX 6000 Ada includes synchronization and output transfer. Model loading and compilation were timed separately. Training budgets and timing boundaries differ. CVAE used 60K updates at batch size 4 per seed. The cascade used 60K FM updates at batch size 32 and 120K RFNet updates at batch size 4. Its recorded time includes coarse-cache generation and overhead. [Benchmark CSV](runs/CIS5180_KDE16K_20261119/five_model_comparison.csv) · [Per-car evidence and timing](docs/REPRODUCIBILITY.md#benchmark-evidence)

## Real-world reconstruction

We developed the photograph-to-partial pipeline in three stages.

1. **Sparse structure from motion.** COLMAP [8] registered all 13 SUV photographs in a single component, with 3,092 scene points and a mean reprojection error of 1.03 px. Only 332 points passed the vehicle silhouette support criterion. The stable cameras were useful for further reconstruction, while the foreground cloud was too sparse and uneven for completion.
2. **Photometric and geometric dense stereo.** Four registered views were used for PatchMatch stereo and depth fusion [9]. The photometric and geometric runs yielded 13,519 and 14,404 cleaned foreground points, respectively. Both recovered more points at wheels and edges, but large gaps remained across smooth body panels. Point counts alone overstated the usable surface coverage.
3. **Single-image geometry with MoGe-2.** A manually drawn mask isolates the vehicle from a monocular point map [10]. On the first SUV case, 45,928 valid masked estimates became 41,425 points after cleaning. Wheel and body landmarks define a proper rotation (+X forward, +Y up), uniform scale, and center in the PCN frame. Deterministic farthest-point sampling selects 2,048 unique points. Frozen KDE, CVAE, and FM + RFNet then complete that partial without real-world retraining.

![SUV side-view observation and three frozen completions](assets/realworld_completion.png)

![Pickup rear-quarter observation and three frozen completions](assets/pickup_rear_completion.png)

The SUV side and pickup rear-quarter rows come from separate single-image inputs. Each row renders its partial and predictions at a common camera and scale. Other camera views of those same clouds are renderings. The six-case archive also contains other independently processed photographs. Learned predictions often restore a coherent body, while visible cues, narrow structures, and unusual vehicle shapes such as a pickup bed can be lost. These comparisons are qualitative because complete real-world references are unavailable. [Six saved cases and reconstruction records](colmap/README.md)

## Pretrained models

| Bundle | Selected source | Interface |
| --- | --- | --- |
| `pcn_cvae16k.zip` | CVAE seed 0 at 50K | Prior-only PCN folding decoder |
| `fm2048_rfnet16k.zip` | FM seed 0 at 50K and its paired RFNet at 120K | Euler50 coarse generation followed by ×8 refinement |

Both predictors accept float32 `(B, 2048, 3)` partials, boolean `(B, 2048)` masks, and explicit JAX keys. They return float32 `(B, 16384, 3)` XYZ. The archives are prepared for GitHub Releases and currently require authorized access. Verify the archive against `SHA256SUMS.txt` before extraction. The loaders check model identity and tensor integrity. The paired bundle needs neither optimizer state nor the generated training cache. [Checkpoint and inference guide](docs/MODEL_INFERENCE_API.md)

## Installation and quickstart

Use Python 3.11. To view a saved case, install the light dependencies and render into a fresh directory.

```bash
python -m pip install -r team_completion/requirements-light.txt
case_dir="$(mktemp -d)"
cp colmap/phase3_model_compare_20261204_211335/{input_partial,kde_output,cvae_output,fm_rfnet_output}.npy "$case_dir/"
python colmap/phase3_tools/render_compare.py --run "$case_dir"
```

For new inputs, see the [CPU KDE example](docs/MODEL_INFERENCE_API.md#cpu-kde), the [CVAE example](docs/MODEL_INFERENCE_API.md#frozen-pcn-cvae), and the [paired FM/RFNet example](docs/MODEL_INFERENCE_API.md#paired-fm2048--rfnet16k). The learned routes use the pinned Linux/JAX environment. [PCN data preparation](data_processing/README.md) · [Training, resolved configurations, and evaluation](docs/REPRODUCIBILITY.md#training-and-evaluation-entrypoints)

## Repository structure

```text
baselines/                    Observation-only KDE
data_processing/              PCN preparation and split-aware loader
experiments/cis5180_16k/       Final CVAE, FM2048, RFNet, and portable pair loader
experiments/cis5180_ablations/ Deterministic PCN and CVAE analyses
team_completion/              Frozen CVAE and shared prediction interface
scripts/ and src/flow3d/       Training and evaluation tools
colmap/                       Reconstruction tools and six frozen cases
runs/                         Selected metrics, configs, and receipts
assets/ and docs/              Figures, reproduction guides, and experiment history
```

## Limitations and future work

The benchmark is confined to one vehicle category and a development cohort. A held-out test cohort, more seeds, and matched compute budgets would help separate architectural effects from training exposure. Chamfer metrics can reward plausible surfaces while missing thin structures or specific vehicle parts. The photographic pipeline still depends on manual masks, landmarks, and scale priors. Broader training geometry, more viewpoints, and real vehicles with complete reference scans would make the transfer evaluation more informative.

## Acknowledgments

This work was supported by computational resources provided by the Predictive Intelligence Lab at the University of Pennsylvania. We gratefully acknowledge the lab for providing GPU resources for model training and experimental evaluation.

## References

1. W. Yuan, T. Khot, D. Held, C. Mertz, and M. Hebert. *PCN: Point Completion Network*. 3DV, 2018. [Paper](https://arxiv.org/abs/1808.00671)
2. A. X. Chang et al. *ShapeNet: An Information-Rich 3D Model Repository*. arXiv:1512.03012, 2015. [Paper](https://arxiv.org/abs/1512.03012)
3. SciPy contributors. *scipy.stats.gaussian_kde*. SciPy Reference Guide, accessed 2026. [Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html)
4. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le. *Flow Matching for Generative Modeling*. ICLR, 2023. [Paper](https://arxiv.org/abs/2210.02747)
5. K. Sohn, H. Lee, and X. Yan. *Learning Structured Output Representation using Deep Conditional Generative Models*. NeurIPS, 2015. [Paper](https://papers.nips.cc/paper_files/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html)
6. H. Wu, H. Luo, H. Wang, J. Wang, and M. Long. *Transolver: A Fast Transformer Solver for PDEs on General Geometries*. ICML, 2024. [Paper](https://proceedings.mlr.press/v235/wu24r.html)
7. Z. Lyu, Z. Kong, X. Xu, L. Pan, and D. Lin. *A Conditional Point Diffusion-Refinement Paradigm for 3D Point Cloud Completion*. ICLR, 2022. [Paper](https://arxiv.org/abs/2112.03530)
8. J. L. Schönberger and J.-M. Frahm. *Structure-from-Motion Revisited*. CVPR, 2016. [Paper](https://doi.org/10.1109/CVPR.2016.445)
9. J. L. Schönberger, E. Zheng, J.-M. Frahm, and M. Pollefeys. *Pixelwise View Selection for Unstructured Multi-View Stereo*. ECCV, 2016. [Paper](https://doi.org/10.1007/978-3-319-46487-9_31)
10. R. Wang, S. Xu, Y. Dong, Y. Deng, J. Xiang, Z. Lv, G. Sun, X. Tong, and J. Yang. *MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details*. NeurIPS, 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/336572db3e99930814d6b328d4220cb6-Abstract-Conference.html)
