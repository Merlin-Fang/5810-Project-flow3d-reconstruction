# Deterministic PCN and CVAE diagnostics

The deterministic PCN control retains the PCN encoder and folding structure. All three selected control checkpoints reached 60K updates. Their mean CD-L1 was 0.008958315 ± 0.000009905, and missing-region coverage at 0.02 was 94.42%. In this comparison the control had higher missing-region coverage than the final cascade.

Additional CVAE experiments measured sensitivity to the latent draw, to using the prior mean, and to shuffled partial observations. These diagnostics help distinguish conditional behavior from the decoder's global shape prior. The principal CVAE row uses the fixed prior-sampling protocol.

[Deterministic per-seed metrics](../../runs/CIS5180_CVAE_ablations_20261119/analysis_audit_20261119/E2_per_seed_metrics.csv) · [Latent-draw diagnostics](../../runs/CIS5180_CVAE_ablations_20261119/analysis_audit_20261119/E1_per_seed_metrics.csv) · [Conditioning diagnostics](../../runs/CIS5180_CVAE_ablations_20261119/analysis_audit_20261119/E3_per_seed_metrics.csv)
