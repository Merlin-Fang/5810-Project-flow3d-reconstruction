# High-resolution completion models

This package implements the PCN-CVAE and the FM2048 + RFNet16K cascade. The deterministic PCN control reuses the PCN architecture in [the ablation package](../cis5180_ablations/).

- **PCN-CVAE.** A masked PointNet-style encoder represents the partial. Training uses a conditional posterior and conditional prior over a 64-dimensional latent, with a KL penalty. A decoder predicts 1,024 centers and folds a local 4 × 4 grid at each center. Prior-only inference returns 16,384 points. [Model source](models.py)
- **FM2048.** The Transolver-style partial encoder provides conditioning for a velocity field over generated points. Training uses Gaussian noise and randomly permuted 2,048-point targets along linear paths. Inference uses 50 Euler steps. [Model source](models.py)
- **RFNet16K.** The PDR-style implementation extracts features from the partial and generated coarse cloud, exchanges features, propagates and upsamples them, and predicts eight points per coarse point. Training uses generated inputs from the selected Stage 1 state. [Refiner source](rfnet.py)

![PCN-CVAE architecture](../../assets/cvae_architecture.svg)

![FM2048 and RFNet16K architecture](../../assets/fm_rfnet_architecture.svg)

Use the [CUDA runtime lock](requirements.lock.txt) and the [16K CLI](../../scripts/cis5180_16k.py). `defaults.json` has pilot settings. The final runs used 60K FM updates, 120K RFNet updates, and 60K CVAE updates per seed. The [reproduction guide](../../docs/REPRODUCIBILITY.md#training-and-evaluation-entrypoints) links the resolved configs, selection, and evaluation records. [Checkpoint access and compatibility](../../docs/MODEL_INFERENCE_API.md) · [Source integrity manifest](source_manifest.json)

The PCN encoder and decoder build on [PCN](https://arxiv.org/abs/1808.00671). RFNet follows the refinement design of [PDR](https://arxiv.org/abs/2112.03530). [PCN MIT notice](licenses/pcn.txt) · [PDR Apache-2.0 notice](licenses/pdr.txt)

For deployment, use the [portable paired loader](portable.py) and the [checkpoint guide](../../docs/MODEL_INFERENCE_API.md#reference-bundles). The portable path loads the verified model parameters using the original inference graph. The [archived-run loader](api.py) remains available for experiment replay.
