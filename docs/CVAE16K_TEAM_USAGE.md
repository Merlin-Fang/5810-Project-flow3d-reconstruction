# CVAE16K reference for teammates

The complete specification and executable examples are in
[MODEL_INFERENCE_API.md](MODEL_INFERENCE_API.md). Use that guide as authoritative;
this page is only a CVAE-specific index.

- **Public loader:** `from team_completion import load_cvae_predictor`;
  `load_cvae_predictor(*, checkpoint_path, allow_cpu=False)`.
- **Batch call:** `predictor(partial, mask, key)` returns float32 `[B,16384,3]`.
- **Convenience call:** `predictor.complete(partial_xyz, partial_mask=None, seed=2026)`
  returns NumPy `[16384,3]`; use the guide's `object_key` for cohort noise.
- **Default reference:** training seed 0, selected update 50K. It is an inference-only
  export, not the entire training checkpoint or three-seed ensemble.
- **Weights:** `/scratch/cis5180-team-merlinf/cvae16k_seed0_u050000/` on the lab
  shared filesystem; fetch with `python -m team_completion fetch-weights --out weights/cvae16k_seed0_u050000`.
- **Identity:** [reference JSON](../team_completion/data/cvae16k_seed0_u050000.json),
  weight SHA256 `d06df63798d521881d856b2582bd5e42aa2aaec063e3c1445cb7f5751cb6ecd1`.
- **Availability limit:** weights are not GitHub release assets. An off-server
  clone needs a transferred bundle before it can infer.
- **Primary result:**0.009884490±0.000020597 CD-L1, mean/sample SD over 3 independent
  training seeds on 100 development-validation cars. This default checkpoint's
  own score is 0.009890420. Repeatedly inspected validation is not a held-out test.
- **Resource boundary:** use a separately available GPU. Do not touch the active
  GPU3 FM/RFNet job, checkpoint/config/source files or launchers.

The export excludes posterior parameters, optimizer and training RNG. It loads
without dataset access and requires no historical FM source dependencies.
