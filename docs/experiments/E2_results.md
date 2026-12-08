# E2 · Patch and anchor conditioning

The patch models use local queries to organize high-resolution generation. We compared standard queries and queries anchored to a coarse observation-derived representation. On 100 development-validation cars, standard patches scored 0.013930249 CD-L1 and anchored patches scored 0.016261740. The matched Vanilla FM capacity baseline scored 0.012795350.

The anchor variant slightly lowered target-to-prediction error compared with standard patches but increased prediction-to-target error. The result motivated examining how local conditioning changes observed structure and instance variation.

[Standard config](../../configs/car_fm_e2_standard.py) · [Anchor config](../../configs/car_fm_e2_anchor.py) · [Paired benchmark](../../runs/vanilla_matched_evaluation_20261104_162101_754937/paired_comparisons.json)
