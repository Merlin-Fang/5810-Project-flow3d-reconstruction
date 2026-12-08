# PCN-CVAE ablation protocol — frozen before full training

November 19, 2026. Root: `runs/CIS5180_CVAE_ablations_20261119/`.
The manifest pins this document, all ablation sources/configs, selected CVAE
receipts and protected original sources. No full run may precede the bounded
preflight. The active GPU 3 FM/RFNet and frozen team API remain unchanged.

## Questions and prespecified comparisons

- **E1:** whether the learned prior's mean reconstructs as well as or better than
  one stochastic latent, and whether prior variation changes useful geometry.
  No retraining. All three completed CVAE seeds are retained.
- **E2, primary:** whether the PCN encoder, coarse/folding decoder and direct
  coarse+dense Chamfer supervision explain much of the CVAE advantage. Three
  fresh deterministic PCN seeds use the same 60K×B4 protocol.
- **E3:** instance conditioning versus a generic shape prior. Normal observations,
  a shuffled-object negative control and fixed-epsilon responses are distinct
  tests. Degradation under shuffled input alone does not prove missing-part
  semantic correctness.

These are development-validation ablations. No official-test access, optional
loss ablation, FM retraining/new seeds, checkpoint rewrite, commit or push.

## Architecture and capacity

The deterministic model reuses the exact audited `PCNEncoder`, `MLP` and
`PCNCVAE.decode` mathematics by read-only import. It has encoder
3→128→256, masked global concatenation, 512→512→1024; 1,024 coarse anchors;
and the same 4×4 folding grid in [-0.05,0.05] and 16,384-point residual decoder.
Input coordinates and masking are unchanged.

Remove posterior encoder/head, conditional Gaussian prior, sampling and KL.
A **single learned affine 1024→64 adapter**, with no activation, supplies
deterministic condition features so the coarse MLP stays 1088→1024→1024→3072
and folding MLP stays 1093→512→512→3. It is not a random latent and does not
consume GT. Reusing the existing decoder's field name `latent=64` denotes only
this deterministic feature width. There are no frozen/dormant zero-input columns.

| Group | Deterministic parameters |
|---|---:|
| Partial encoder | 821,504 |
| Linear condition adapter | 65,600 |
| Coarse decoder | 5,313,536 |
| Folding decoder | 824,323 |
| Trainable and inference-active total | **7,024,963** |

Preflight asserts counts from initialized NNX parameter trees and nonzero finite
gradients in all four groups. CVAE has 8,633,603 trainable / 7,254,659
inference-active parameters: the control is smaller by 1,608,640 / 229,696.
This is an explicit capacity/conditioning-design confound, not a strict
capacity-matched causal isolation of variational learning. No additional redesign
or capacity-matching variant is authorized.

## Matched E2 training

Seeds 0/1/2, each freshly initialized from its declared NNX seed, with **no
checkpoint/pretrained/pilot initialization**. A short preflight state is never
used to initialize a full run. Input `(B,2048,3)` float32 and bool mask; output
coarse `(B,1024,3)` and dense `(B,16384,3)` in native released coordinates.
Inference is `predict(model, partial, mask)`; it has no seed or GT argument.

`loss = exact_CD_L1(coarse, full_GT16K) + exact_CD_L1(dense, full_GT16K)`.
The unchanged tiled implementation uses query tiles512/reference tiles2048,
exact nearest assignments and its validated piecewise gradient. No sampled
Chamfer. No KL or stochastic mechanism.

All seeds use 60,000 updates, B4, 240,000 pair presentations, released 5,677×8
=45,416 training pairs; the same seed-specific `epoch_order` policy as CVAE;
Adam with global gradient clipping1, peak LR1e-4, warmup100, cosine horizon60K,
end LR1e-5. No early stopping. All models are initialized independently, including
decoder layers; removing Gaussian modules changes their RNG consumption, so
matching seed labels does not imply identical decoder initialization to CVAE.

Save complete model, Adam/counter, RNG, data cursor and configuration receipts at
update0 and every1K through60K. State/RNG/cursor are validated on restore.
Validate all100 cars at10K,20K,30K,40K,50K,60K. Select minimum scheduled
canonical fullGT16K CD-L1, retaining earlier update on ties, just as the CVAE
policy; DET has no inference draw. Retain both latest/final and best. Report all
three selected checkpoints and mean±sample SD across training seeds, never the
best training seed. The original CVAE selection used inference seed2026.

## E1 sampling

Use the already selected CVAE seed0/50K, seed1/60K, seed2/60K, pinned by
`CVAE_references.json`. Restore the original audited weights and sampler.

- **A:** one prior sample per object, base2026 and original
  `fold_in(PRNGKey(base), first4 little-endian SHA256(object_id|view0))`.
  Require bitwise replay of every saved audited primary output and mean score
  agreement <1e-12 before accepting each seed.
- **B:** `z=prior_mu(partial_condition)`, unchanged decoder, no posterior/GT.
  This mode has no inference sampling seed.
- **C:**16 independent bases `2026+100000*(draw+1)`, draw0…15, same per-object
  fold-in. None overlaps A. Score all draws; no best-of16 or GT-selected outputs.

Save all per-car/per-draw CD-L1/L2, directionals, coverage, robust dimensions,
per-draw cohort summaries and per-car draw SDs. Primary MC expectation averages
all16 draws equally for each of100 objects. Report paired B−A and MC-car-mean−A
object bootstrap intervals (10K resamples, NumPy seed5180). Inference-draw SD,
per-car CD SD and training-seed SD remain separate. Save complete MC clouds,
fixed draw0/draw1 point-set distances and indexed RMS, coverage/dimension
variability. Point placement changes do not prove structural alternatives;
contact sheets must be interpreted accordingly.

## E3 conditioning and geometry

Use all100 cars for each completed CVAE seed. Normal predictions reuse verified
E1-A. Shuffle with NumPy seed5180, repeatedly draw permutations until there are
no self-matches; save the exact bijection. Move the source observation **and its
mask** together, keep the original target object's epsilon/key and compare with
its original GT. This is deliberately mismatched input, not a completion score
for the source car. For fixed-noise conditional response, every car uses the
same epsilon from `normal(PRNGKey(2026),(64,))`; prior mu/std and decoder still
depend on that car's partial. No posterior is evaluated.

Save features, prior mu/std, normal/shuffled point-set changes, dimension/coverage
changes, GT proportion correlations and predicted/GT across-car SD ratios.
Use50 fixed adjacent object pairs to compare fixed-noise output and GT variation.
Robust length/width/height are 95th−5th percentile spans along X/Z/Y; full bbox
spans are also retained. Low length variance can coexist with meaningful
conditioning. Check prepared and released validation views; if only view0 is
available, explicitly skip alternate-view analysis. Never synthesize views or
open official-test geometry.

## Shared metrics, artifacts and figures

All predictions are float32 `(16384,3)` vs fullGT16384, native coordinates, the
same frozen100 IDs/view0 from the team cohort manifest. Reuse unchanged
`src.flow3d.evaluation.metrics.chamfer_distance`: half-symmetric unsquared
Euclidean CD-L1 and squared CD-L2 with directional unsquared means. Equal object
weights; no alignment, target subsampling, normalization or oracle selection.
GT coverage at.02/.04; missing region = GT farther than.03 from observed partial;
lower-body proxy = GT Y below its25th percentile. Proxies are not semantic labels.

Selected DET predictions use the shared `prediction.npz` (`xyz` only) plus JSON
metadata structure, with a documented **v2 nullable-seed extension**:
`inference.seed=null`, `reproducibility.deterministic=true`, directory
`infer_deterministic`. The frozen v1 exporter/evaluator rejects null seeds, so it
is not modified. The isolated `outputs.load` accepts v1/v2 and checks geometry,
identity and checksums; selected exports are reloaded and scored through the
unchanged shared Chamfer evaluator. Do not give DET a fake seed2026 or random
draw. Stochastic exports remain v1. Train and inference seed fields stay separate.

Per-object CSVs identify model/mode, training seed, inference seed if applicable,
object/view, checkpoint and canonical metrics. NPZ, raw NPY clouds, configurations,
initialization hashes, checkpoints, learning curves and completion/failure receipts
remain under this isolated root. No large arrays are committed.

Use the unchanged prespecified eight-object display cohort (indices99,98,93,79,
46,85,58,62), including tall/elongated examples. Final E2 figures additionally
show explicitly labeled easiest/median/hardest by three-seed DET mean CD, without
altering metrics. Display CVAE seed0 by declaration, not best-seed selection.
All points are plotted; Y-up display `(X,Z,Y)`, shared bounds covering every
method, marker area.65, common color scale and isometric(20,-55), side(0,-90),
top(90,-90) cameras. Individual PNGs, contact sheets and selection JSON are saved.
Visual conclusions remain separate from quantitative conclusions.

## Scheduling, validation and reproduction

PhysicalGPU0→DETseed0; GPU1→DETseed1; GPU2→E1→E3→DETseed2. GPU3 is excluded.
Admission checks reject any occupied device. No existing process is signaled;
there is no GPU-sharing killer. If a later stage's GPU is occupied, record pending
and exit rather than compete. After admission, normal scheduling handles arrivals.
Never use CPU or GPU3 as fallback. Use the validated compiler flags:

```text
--xla_gpu_deterministic_ops=true --xla_gpu_enable_scatter_determinism_expander=true --xla_gpu_enable_triton_gemm=false
XLA_PYTHON_CLIENT_PREALLOCATE=false
```

Preflight runs3 optimizer steps per seed on its assigned device. Validate shapes,
finite/nonzero group gradients, masking/repeated inference, independent Chamfer
values/gradients and fresh initialization. Save0/2, then restore2 in a **fresh
process**, reproduce step3 model+optimizer+RNG/cursor/metrics exactly. Horizon
stays60K throughout. Preflight directories are disjoint from full-run directories.

Each detached supervisor and worker records physical placement/PIDs/logs; GPU
locks are inherited by workers to prevent duplicates after supervisor failure.
Up to2 automatic retries for recoverable OS interruptions/signals restore the
latest complete checkpoint; hard numerical/CUDA errors stop. Incomplete
checkpoints/evaluations are quarantined rather than accepted or overwritten.
Full stages have explicit success receipts. No ongoing Codex/SSH connection is
needed. Standalone collection is idempotent and only reports completion once
E1/E3 and all3 DET seeds have success receipts.

From the repo root, with the verified existing environment:

```bash
# Prepare once, before preflight; existing frozen manifests are verified.
python -m experiments.cis5180_ablations.prepare
# Each bounded preflight first; run these on their named idle devices.
/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python -m experiments.cis5180_ablations.runner preflight --gpu 0
/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python -m experiments.cis5180_ablations.runner preflight --gpu 1
/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python -m experiments.cis5180_ablations.runner preflight --gpu 2
# Launch uses nohup + new session + /dev/null stdin + persistent logs.
/scratch/merlinf/miniconda3/envs/flax-nnx/bin/python -m experiments.cis5180_ablations.runner launch
# Read-only status; no JAX import or GPU allocation:
python -m experiments.cis5180_ablations.runner status
# Automatic at route completion; also safe to invoke later:
PYTHONDONTWRITEBYTECODE=1 /scratch/merlinf/miniconda3/envs/flax-nnx/bin/python -m experiments.cis5180_ablations.collect
tail -F runs/CIS5180_CVAE_ablations_20261119/GPU0/supervisor.log
```

Run a preflight only once in a fresh root; completed preflight states are not
silently overwritten. `launch` refuses duplicate workers and diagnosed hard
failures. A pending route can use the same launch command once its GPU is free.
Check `GPU*/process.json` for the actual current worker log, especially GPU2's
stage transitions. Results remain pending in the results report until completion.
