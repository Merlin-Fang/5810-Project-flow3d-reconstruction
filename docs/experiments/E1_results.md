# E1 · Generated-point interaction

We compared set pooling and slice attention with the Vanilla FM capacity baseline. Both E1 runs completed 60,000 updates and selected their 45,000-update checkpoints on the fixed eight-car validation monitor. The matched 100-car evaluation used the same reference and sampling convention.

Set pooling increased mean CD-L1 by 15.07% and slice attention by 14.82% over Vanilla FM. Both directional errors increased. Slice attention had a slightly lower mean CD-L1 than pooling, while pooling had lower error on 57 of 100 cars. The small aggregate difference between E1 variants does not settle the architecture choice.

[E1.1 config](../../configs/car_fm_e1_set_pool.py) · [E1.2 config](../../configs/car_fm_e1_slice_attention.py) · [Matched evaluation](vanilla_matched_evaluation.md)
