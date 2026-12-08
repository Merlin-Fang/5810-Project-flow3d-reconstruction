# E3 · Conditioning encoder ablation

We compared the existing Transolver-style encoder with LinearNO and a control without slice attention in a matched 2,000-update pilot. LinearNO increased variation across point representations and improved mean completion CD against the fresh original encoder. The no-slice-attention control performed similarly in this pilot with fewer parameters and higher throughput.

All three models contracted instance shape variation. One initialization and a short training budget leave the long-run ranking and the behavior on unusual vehicles unresolved.

[Encoder ablation implementation](../../models/encoder_ablation_fm.py) · [Subsequent conditioning study](E4_longrun_convergence.md)
