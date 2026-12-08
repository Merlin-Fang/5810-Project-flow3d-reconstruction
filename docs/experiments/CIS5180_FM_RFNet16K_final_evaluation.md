# FM2048 + RFNet16K final evaluation

We selected the seed-0 FM checkpoint at 50K from a completed 60K run. Euler50 samples from that state supplied the frozen coarse training inputs for RFNet. The selected RFNet checkpoint was at 120K. The benchmark calls the complete pair with batch one on the 100 development-validation objects.

The actual batch-one result is 0.008699601 CD-L1, with prediction-to-target 0.008498716 and target-to-prediction 0.008900486. Its checkpoint-selection score using cached coarse inputs was 0.008699673. Inference used 9.990M active parameters and took 155.12 ms warm on RTX 6000 Ada, compared with 2.98 ms for the matched CVAE timing. The cascade is represented by one training run.

[Paired identities](../../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/pipeline_identity.json) · [Per-car evaluation](../../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/FM_RFNet_per_car.csv) · [Timing protocol](../../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/pipeline_timing.json)
