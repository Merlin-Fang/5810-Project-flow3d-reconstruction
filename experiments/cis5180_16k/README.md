# Fresh16K course-project pipeline

This package implements a scratch PCN-style CVAE and a scratch E6 FM2048 plus a PDR-style RFNet2048→16K. It is separate from historical model code/checkpoints. The preparation task runs only bounded pilots. **Full experiments require separate user authorization; none are launched by preparation.** The main results and exact counts are in [the readiness report](../../docs/experiments/CIS5180_16K_training_readiness.md).

## Environment and data

Python3.11/Linux, NVIDIA CUDA12-capable driver, and the GPU versions in `requirements.lock.txt` reproduce the verified runtime. For a new environment:

```bash
python -m venv .venv-cis5180
source .venv-cis5180/bin/activate
python -m pip install -r experiments/cis5180_16k/requirements.lock.txt
```

Use the repository's released PCN Cars paired data at `data/pcn/processed/cars_official_v1/`. Prepare or mount it using the existing data-processing tools; no historical run directory is needed. Training/evaluation validate the dataset schema, IDs, split separation, file hashes, native coordinates and full GT16K. Official-test files are never opened. Shared FPS2048 **labels** may be reused across seeds; they contain no learned features or pretrained weights.

Inspect availability and select one idle GPU2/3 for each process:

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_enable_scatter_determinism_expander=true --xla_gpu_enable_triton_gemm=false'
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
python scripts/cis5180_16k.py prepare-data
```

The CLI checks that the selected GPU is idle before model initialization and verifies actual NVML process placement. It refuses CPU training and never signals another process. If another job arrives after launch, there is no GPU-sharing supervisor or automatic termination policy. Actual CUDA/numerical failures are reported and stop the bounded invocation. A `/tmp/cis5180_16k_compilation_cache` cache speeds repeated compilation; removing it affects startup time, not correctness or checkpoint availability.

## Model definitions and adaptations

**CVAE:** the PCN encoder uses pointwise `3→128→256`, masked max/broadcast concatenation, then `512→512→1024` and max. A separate encoder of the same structure consumes GT only for the training posterior. Conditional prior is `c1024→256→(mu64,logvar64)`; posterior uses `[c1024,GT1024]→256→(mu64,logvar64)`. The coarse decoder `[c,z]1088→1024→1024→3072` gives 1024 centers. The folding decoder concatenates the original4×4 grid on `[-.05,.05]^2`, center XYZ, and `[c,z]`, then applies `1093→512→512→3` residual offsets to produce16384 points. Activations and last-linear behavior follow the official PCN implementation. Conditional latent heads, the posterior encoder, and KL are our CVAE adaptation; the original PCN is deterministic.

Loss is `CD-L1(coarse1024,GT16K) + CD-L1(dense16K,GT16K) + beta*KL(q||p)`. Dense/coarse weights are fixed at1, rather than the paper's scheduled dense weight. `beta=1e-4*min(1,(update+1)/6000)`; KL sums64 dimensions, then averages cars. Log variances are bounded to[-8,6]. KL-active dimensions use mean per-dimension KL>0.01nats; evaluation also reports posterior-mean variance>0.01. Short pilots cannot establish absence of posterior collapse. Primary evaluation uses only the conditional prior; GT-conditioned posterior outputs are explicitly diagnostic.

**FM2048:** existing E6 encoder (three width128 slicing-attention blocks,32 tokens followed by their mean) and C0 conditional field (three generated self-attention/FiLM/FFN blocks) are retained. Only generated resolution becomes2048. All parameters are freshly initialized; no historical run config or weights are loaded. Independent Gaussian/target-permutation coupling, one time per cloud, velocity MSE and Euler50 remain. Dormant legacy spatial/memory arrays are reported separately and excluded from Adam. Both the scratch encoder and active field use the same LR; there is no pretrained-encoder LR attenuation.

**RFNet:** this is a documented PDR-style JAX adaptation, **not the original PyTorch network**. It retains two independent four-level geometry paths with FPS counts1024/256/64/16; coarse feature widths32/64/128/256/512 and partial widths32/32/64/64/128; radius neighborhoods0.1/0.2/0.4/0.8 with32 neighbors; local channel attention; four encoder and five decoder Feature Transfer modules; learned K8 Point Adaptive Deconvolution with the official11 geometry/distance channels; skip connections; global partial PointNet conditioning; and the official27-output displacement convention for8× upsampling. Output is `coarse + .001*center_displacement + .001/sqrt(8)*child_displacement`, with8 children per parent and no retained extra parent. Dense CD-L1 supervision follows the official16K `cd_p` configuration; intermediate-center loss weight is0.

JAX adaptations include GPU-native deterministic FPS/kNN/gather in place of PyTorch/CUDA-only extensions; nearest K within each radius rather than CUDA's first K; explicit ragged masks and masked GroupNorm; a small stem projection; global-feature additions at block outputs; and modest attention/normalization wiring differences. GroupNorm uses valid spatial entries and a channel-compatible group count; upstream's partial-channel normalization is not claimed identical. Native PCN coordinates are preserved: no MVP mirror preprocessing, random pose augmentation, category embedding or dataset×2 transform is used. Published radii and displacement scale are retained in native units. These differences are documented rather than described as exact upstream reproduction.

Stage2 trains only on a manifest-checked generated cache from its **own** Stage1 seed/checkpoint, never oracle GT2048. Stage1 is absent from the Stage2 optimizer. Full-purpose caches require an appropriately completed Stage1 and every released training pair. Pilot caches are rejected for full-purpose RFNet training.

## Bounded reproduction and actual resume

Use a new output root; files and checkpoint directories are created exclusively. The following commands are bounded examples, matching the verified pilot budgets:

```bash
export CIS5180_RUN_ROOT=runs/CIS5180_reproduction_NEW
python scripts/cis5180_16k.py train --model cvae --seed 0 --run "$CIS5180_RUN_ROOT/CIS5180_cvae_seed0" --stop-after 100 --record-next
python scripts/cis5180_16k.py train --model cvae --seed 0 --run "$CIS5180_RUN_ROOT/CIS5180_cvae_seed0" --stop-after 150 --resume
python scripts/cis5180_16k.py train --model fm --seed 0 --run "$CIS5180_RUN_ROOT/CIS5180_fm_seed0" --stop-after 100 --record-next
python scripts/cis5180_16k.py train --model fm --seed 0 --run "$CIS5180_RUN_ROOT/CIS5180_fm_seed0" --stop-after 150 --resume
python scripts/cis5180_16k.py cache --stage1-run "$CIS5180_RUN_ROOT/CIS5180_fm_seed0" --out "$CIS5180_RUN_ROOT/coarse_seed0" --limit 128
python scripts/cis5180_16k.py train --model rfnet --seed 0 --run "$CIS5180_RUN_ROOT/CIS5180_rfnet_seed0" --coarse-cache "$CIS5180_RUN_ROOT/coarse_seed0" --stop-after 50 --record-next
python scripts/cis5180_16k.py train --model rfnet --seed 0 --run "$CIS5180_RUN_ROOT/CIS5180_rfnet_seed0" --stop-after 100 --resume
python scripts/cis5180_16k.py evaluate --run "$CIS5180_RUN_ROOT/CIS5180_cvae_seed0" --out "$CIS5180_RUN_ROOT/eval_cvae" --cars 100 --seed 2026
python scripts/cis5180_16k.py evaluate --run "$CIS5180_RUN_ROOT/CIS5180_rfnet_seed0" --out "$CIS5180_RUN_ROOT/eval_fm_rfnet" --cars 100 --seed 2026
```

All models retain their full proposed LR horizons during the short prefixes: CVAE60K, FM7.5K, RFNet6K, independent of stop-after. Each invocation creates an Orbax checkpoint containing model, Adam, RNG and counters, plus a receipt containing dataset cursor/epoch/next pair rows, seed, dataset/cache fingerprints, config hash, and state hashes. Core source hashes and configs are checked on restore. CLI/API entry points additionally verify43 runtime source files, including imported legacy helpers, against `source_manifest.json`. Profiling/report helpers are outside that training-source guard. Initial checksums differ across seeds0/1/2 and match exactly on seed replay.

`--record-next` saves a reference continuation after the stop checkpoint, then exits. That reference update is discarded; the next Python process restores the stop checkpoint and must reproduce inputs, metrics and complete model/optimizer/RNG/cursor exactly. A mismatch stops instead of silently relaxing tolerance. Reference checks are separate from the actual150/150/100 pilot trajectories. Checkpoints are immutable; `latest.json` is the only rolling pointer. Resuming requires explicit `--resume` and matching seed/model/purpose/config/source.

For full-purpose training, checkpoints are saved every1000updates and at monitoring boundaries. Eight-car monitoring runs at CVAE10K, FM2.5K and RFNet1K intervals, with explicit posterior diagnostics for CVAE. The independent final evaluation uses all100 validation cars and seeds2026/2027/2028, without best-of selection. FM Stage1 metrics use GT FPS2048; both complete pipelines use GT16K. Frozen pilot checkpoint quality is not evidence of final architecture performance.

## One inference API

```python
from experiments.cis5180_16k.api import load_completion
predictor = load_completion("runs/.../CIS5180_cvae_seed0")
# Or pass the RFNet run; its exact paired FM checkpoint is loaded from provenance.
completed = predictor(partial, mask, key)  # [B,16384,3], native coordinates
```

No GT argument exists. Keys may be one batch key or per-car `[B,2]` keys; evaluation/cache use stable per-object/view keys so noise samples do not depend on batch grouping. The thin adapter composes the same audited model kernels; checkpoint compatibility covers the underlying model, training, data and evaluation definitions.

## Prepared full-run plan, not launched

```bash
python scripts/cis5180_16k.py pipeline --route cvae --seeds 0 1 2 --purpose full --root runs/CIS5180_final_NEW
python scripts/cis5180_16k.py pipeline --route fm_rfnet --seeds 0 1 2 --purpose full --root runs/CIS5180_final_NEW
```

These print a plan and allocate no GPU. `--execute` is the explicit execution switch for separately authorized work; `--resume` skips completed stages and restores partial training. One route can later run on GPU2 while the other runs on GPU3. Every seed gets fresh parameters, an independent optimizer/data order, its own Stage1 cache, and separate directories. Pilot checkpoints are never treated as full-run initializations. Candidate budgets remain subject to review, especially the small24K-presentation Stage2 budget. No `nohup` job is part of preparation.

## Tests and audits

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p test_cis5180_16k.py -v
python scripts/cis5180_16k.py audit --what inventory --out runs/CIS5180_inventory_NEW
python scripts/cis5180_16k.py audit --what loss --out runs/CIS5180_loss_NEW
python scripts/cis5180_16k.py audit --what model --model cvae --tiles 512 2048 --out runs/CIS5180_cvae_benchmark_NEW
```

CPU is used only for independent numerical references/offline analysis. Model pilots and timing probes run on the checked GPU. Tests cover exact Chamfer values/gradients against independent small dense references, finite differences, non-squared/squared and directional normalization, zero norms, ragged FPS/kNN, PDR11-channel grouping and adaptive propagation, GroupNorm, PCN masks and seed replay. GPU audits capture full gradients, compiled memory and repeated full-update hashes. Warm synchronized end-to-end pilot timing includes loading, transfers, updates and logging; compilation, checkpointing, monitoring, cache preparation and validation are reported separately. Component timings are measured separately and are not assumed additive under XLA fusion.

References: [PCN paper](https://arxiv.org/html/1808.00671v3), [official PCN model](https://github.com/wentaoyuan/pcn/blob/master/models/pcn_cd.py), [PDR paper](https://arxiv.org/html/2112.03530v2), [official PDR16K configuration](https://github.com/ZhaoyangLyu/Point_Diffusion_Refinement/blob/857fcd176dcc9c1a93a9fec27390502fa6c9e29d/pointnet2/exp_configs/mvp_configs/config_refine_and_upsample_16384_pts_standard_attention_10_trials.json). Reference snapshots and their provenance are retained under the readiness run's `references/`.
