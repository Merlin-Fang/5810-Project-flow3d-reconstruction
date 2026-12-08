# E5 · Deterministic coarse completion

A deterministic decoder used the same frozen global observation representation as the comparable 512-point FM controls. It predicted 512 coordinates from learned query templates without noise. At the 960,000-presentation comparison, it scored 0.023807 mean CD-L1, compared with 0.029355 for the extended global FM and 0.029342 for the extended alternative-conditioning FM.

The coarse study asks how much shape comes from the conditioning and deterministic architecture. The final deterministic PCN comparison uses a separate 16,384-point decoder and three training seeds.

[Historical coarse controls](../../models/e6_coarse_control.py) · [Final deterministic PCN study](CIS5180_CVAE_ablation_results.md)
