# Vehicle point-cloud completion

Complete a sparse vehicle point cloud into 16,384 points. This repository compares an observation-only KDE baseline, Vanilla Flow Matching, a conditional VAE, deterministic PCN, and a two-stage Flow Matching model with an RFNet refiner.

![Pipeline from prepared partial point clouds and photographs to vehicle completion](assets/pipeline.svg)

## Benchmark

We evaluated 100 PCN/ShapeNet Cars development-validation objects using released view 00, native coordinates, and equal weighting across objects. Lower CD-L1 is better. The ± values are sample standard deviations across independent training-seed means. This cohort was used for model selection.

| Method | CD-L1 × 1,000 ↓ | Training runs |
| --- | ---: | ---: |
| Observation-only Gaussian KDE | 27.626 | — |
| Vanilla Flow Matching | 12.795 | 1 |
| PCN-CVAE | 9.884 ± 0.021 | 3 |
| Deterministic PCN | 8.958 ± 0.010 | 3 |
| FM2048 + RFNet16K | **8.700** | 1 |

The [CVAE](assets/cvae_architecture.svg) decodes a conditional latent through a PCN-style folding decoder. [FM + RFNet](assets/fm_rfnet_architecture.svg) generates 2,048 coarse points with 50 Euler steps and refines them to 16,384. FM + RFNet had the lowest mean Chamfer distance in this comparison. CVAE ran in **2.98 ms** versus **155.12 ms** for FM + RFNet in the matched warm batch-one GPU benchmark. Deterministic PCN covered more of the missing region at the reported threshold (**94.42%** versus **92.51%** for FM + RFNet).

[Benchmark CSV](runs/CIS5180_KDE16K_20261119/five_model_comparison.csv) · [Quantitative figure](assets/cd_l1.png) · [Protocols and results](docs/REPRODUCIBILITY.md#benchmark-evidence)

## From photographs to point clouds

We explored COLMAP sparse reconstruction and dense stereo, then used MoGe-2 to estimate visible vehicle geometry from individual photographs. Manual masks and landmarks support foreground filtering, alignment, and uniform scaling before farthest-point sampling. Six saved cases include the prepared partial and three completions. Their complete geometry is unknown, so the comparison is qualitative.

![Saved SUV partial and KDE, CVAE, and FM plus RFNet completions in a common view](assets/realworld_completion.png)

[Reconstruction methods and saved cases](colmap/README.md)

## Quickstart

Use Python 3.11. The light environment is enough for CPU KDE and rendering the saved output above.

```bash
python -m pip install -r team_completion/requirements-light.txt

case_dir="$(mktemp -d)"
cp colmap/phase3_model_compare_20261204_211335/{input_partial,kde_output,cvae_output,fm_rfnet_output}.npy "$case_dir/"
python colmap/phase3_tools/render_compare.py --run "$case_dir"
```

Start with the [inference guide](docs/MODEL_INFERENCE_API.md) for CPU KDE on your own XYZ data. The [reproduction guide](docs/REPRODUCIBILITY.md) covers the PCN dataset, exact configurations, CUDA dependencies, and evaluation. Checkpoints require authorized external access. A fresh checkout can inspect the saved results without model weights.

## Code and references

- [Completion models](experiments/cis5180_16k/README.md), [observation-only KDE](baselines/README.md), and [PCN data preparation](data_processing/README.md)
- [Development experiments](docs/experiments/README.md) and [figure provenance](assets/README.md)
- [PCN](https://arxiv.org/abs/1808.00671), [Flow Matching](https://arxiv.org/abs/2210.02747), [Transolver](https://arxiv.org/abs/2402.02366), [PDR](https://arxiv.org/abs/2112.03530), [COLMAP](https://colmap.github.io/), and [MoGe-2](https://arxiv.org/abs/2507.02546)
