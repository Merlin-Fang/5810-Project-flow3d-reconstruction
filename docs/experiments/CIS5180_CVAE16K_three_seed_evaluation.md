# PCN-CVAE16K three-seed evaluation

Three independently trained models used the same architecture and 60,000-update budget. Their selected updates were 50K, 60K, and 60K. We drew one conditional prior sample per development-validation object for the main comparison.

CD-L1 was 0.009884490 ± 0.000020597 across the three training-seed means. The frozen inference bundle corresponds to seed 0 at 50K. Its prediction identity and the family-level average serve different purposes. Prior-mean, posterior, and repeated-draw diagnostics are kept distinct from the main prior-sampled result.

[Per-seed results](../../runs/CIS5180_CVAE16K_three_seed_evaluation_20261118_164430/per_seed_summary.csv) · [Protocol](../../runs/CIS5180_CVAE16K_three_seed_evaluation_20261118_164430/protocol.json) · [Frozen CVAE identity](../../team_completion/data/cvae16k_seed0_u050000.json)
