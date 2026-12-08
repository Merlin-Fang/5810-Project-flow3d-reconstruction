# E6 · Coarse-to-fine refinement

The low-resolution study compared refiners conditioned on flow, diffusion, and deterministic 512-point generators. The matched FM512 → RF2048 route achieved CD-L1 0.016616642 against the full 16K reference. Direct 2,048-point Vanilla sampling scored 0.017071399. The coarse source affected the downstream geometry, motivating a stronger 2,048-point generator for the final cascade.

The final 16K model uses a larger PDR-style refiner and is evaluated separately from these 2,048-point predictions.

[Historical refiner](../../models/e6_rfnet.py) · [Final refiner](../../experiments/cis5180_16k/rfnet.py) · [Final evaluation](CIS5180_FM_RFNet16K_final_evaluation.md)
