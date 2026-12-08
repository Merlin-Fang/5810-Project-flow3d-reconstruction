# Matched Vanilla Flow Matching evaluation

The primary Vanilla baseline is the capacity model at 60,000 updates. We restored the original configuration and evaluated one 16,384-point prediction per car with Euler50 under the matched inference protocol.

The primary row gives mean CD-L1 0.012795350, with prediction-to-target and target-to-prediction means 0.016238597 and 0.009352102. A wider exploratory capacity run had a separate selection and result. Earlier proposal-time scores used a different checkpoint. The matched capacity row is the one included in the five-method benchmark.

[Protocol](../../runs/vanilla_matched_evaluation_20261104_162101_754937/evaluation_protocol.json) · [Summary](../../runs/vanilla_matched_evaluation_20261104_162101_754937/matched_summary.json) · [Per-car metrics](../../runs/vanilla_matched_evaluation_20261104_162101_754937/capacity/per_object_metrics.csv) · [Replay source](../../scripts/vanilla_matched_evaluation.py)
