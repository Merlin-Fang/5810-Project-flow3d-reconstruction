# E4 · Coarse conditioning and training duration

We moved to a 512-point generator to separate coarse shape formation from refinement. The conditioning comparison varied which global and spatial observations reached the generated-point base distribution and the velocity field. Follow-up extensions checked whether longer training changed the ordering of the global and observation-conditioned arms. Neither of those extensions materially resolved the contraction of instance-specific shape.

The later refiner study reused the coarse controls to distinguish coarse geometry errors from upsampling errors. This was a lower-resolution development benchmark with its own training schedule.

[Coarse configuration](../../configs/car_fm_e4_base.py) · [Conditioning implementation](../../models/coarse_conditioning_fm.py) · [Deterministic coarse control](E5A_deterministic_coarse_baseline.md)
