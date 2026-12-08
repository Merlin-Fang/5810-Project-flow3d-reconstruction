# Experiment history

## Final benchmark

- [Matched Vanilla FM evaluation](vanilla_matched_evaluation.md)
- [PCN-CVAE three-seed evaluation](CIS5180_CVAE16K_three_seed_evaluation.md)
- [Deterministic PCN and CVAE ablations](CIS5180_CVAE_ablation_results.md)
- [FM2048 + RFNet16K evaluation](CIS5180_FM_RFNet16K_final_evaluation.md)

## Development experiments

| Study | Question |
| --- | --- |
| [E1](E1_results.md) | Do alternative generated-point interaction layers improve direct 16K FM? |
| [E2](E2_results.md) | Do local patches and anchored queries improve reconstruction? |
| [E3](E3_linearno_encoder_ablation.md) | Does the conditioning encoder preserve variation across inputs? |
| [E4](E4_longrun_convergence.md) | Does more training or richer conditioning help the 512-point generator? |
| [E5](E5A_deterministic_coarse_baseline.md) | How does a deterministic coarse decoder compare with the generative controls? |
| [E6](E6_three_way_refinement.md) | How do the coarse generator and refiner each affect surface accuracy? |

Earlier experiments used different resolutions, budgets, and selection criteria. Consult the [final protocol](../REPRODUCIBILITY.md#data-and-metric) before comparing their numbers. Full logs, intermediate outputs, and historical checkpoints are retained in the research archive.
