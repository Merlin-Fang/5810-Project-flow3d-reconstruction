# Reproducing the vehicle-completion benchmark

## Data and metric

Use the released PCN Cars category `02958343`, with 5,677 training objects × 8 partial views and 100 development-validation objects with view 00. The frozen [cohort manifest](../team_completion/data/pcn_cars_development_v1.json) identifies the validation objects. Use the official coordinate frame and the full 16,384-point target. Preserve ragged valid observations and pad only for model input. [Dataset setup and split controls](../data_processing/README.md)

CD-L1 is half the sum of the two directional means of Euclidean nearest-neighbor distance. The raw CSV stores native-coordinate distances and the README reports CD-L1 × 1,000. Score each validation object once and average the 100 objects equally. Missing-region coverage uses ground-truth points more than 0.03 native units from the partial and counts the fraction within 0.02 of the prediction. Checkpoint selection used the development cohort. The CVAE and deterministic PCN ± values are sample standard deviations of three training-seed means.

## Benchmark evidence

| Method or evidence | Saved records |
| --- | --- |
| Five-method comparison | [CSV with means, directions, coverage, parameter counts, latency and training time](../runs/CIS5180_KDE16K_20261119/five_model_comparison.csv) |
| Observation-only KDE | [Per-car metrics](../runs/CIS5180_KDE16K_20261119/per_car_metrics.csv) · [Protocol and parameters](../runs/CIS5180_KDE16K_20261119/config.json) |
| Vanilla FM16K | [Matched summary](../runs/vanilla_matched_evaluation_20261104_162101_754937/matched_summary.json) · [Capacity baseline per car](../runs/vanilla_matched_evaluation_20261104_162101_754937/capacity/per_object_metrics.csv) · [Checkpoint provenance](../runs/vanilla_matched_evaluation_20261104_162101_754937/checkpoint_provenance.json) |
| PCN-CVAE16K | [Three seeds](../runs/CIS5180_CVAE16K_three_seed_evaluation_20261118_164430/per_seed_summary.csv) · [Protocol](../runs/CIS5180_CVAE16K_three_seed_evaluation_20261118_164430/protocol.json) · [Timing scope](../runs/CIS5180_CVAE16K_three_seed_evaluation_20261118_164430/training_timing_clarification.json) |
| Deterministic PCN | [Three seeds and matched CVAE references](../runs/CIS5180_CVAE_ablations_20261119/analysis_audit_20261119/E2_per_seed_metrics.csv) · [Per-car metrics](../runs/CIS5180_CVAE_ablations_20261119/analysis_audit_20261119/all_model_per_car_metrics.csv) |
| FM2048 + RFNet16K | [Per-car metrics](../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/FM_RFNet_per_car.csv) · [Protocol](../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/protocol.json) · [Warm timing](../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/pipeline_timing.json) · [Matched CVAE timing](../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/CVAE_latency.json) |

The final FM + RFNet row uses the actual warm batch-one evaluation, CD-L1 0.008699601. The scheduled evaluation that selected the checkpoint used a frozen coarse validation cache and gave 0.008699673. The two values describe distinct inference paths. Warm timings exclude model loading and compilation and include synchronization and output transfer. CVAE has 7.255M inference-active parameters and FM + RFNet has 9.990M. Batch sizes and training exposure differ across methods.

## Training and evaluation entrypoints

The [JAX/Flax/Orbax lock](../experiments/cis5180_16k/requirements.lock.txt) describes the reference Linux Python 3.11/CUDA12 stack. [Data requirements](../data_processing/requirements.txt) support preparation. The historical Vanilla FM trainer enables W&B through its config and uses that dependency when enabled. Use an independently configured environment for any replay.

| Route | Entrypoint and resolved configuration |
| --- | --- |
| KDE | [CPU benchmark runner](../experiments/kde_baseline/run.py) with `--data` and a fresh `--out`. [Aggregation source](../experiments/kde_baseline/summarize.py) reads the KDE and cross-model summaries under their original run paths. |
| Vanilla FM | [Training CLI](../scripts/train.py) with `--config car_fm_capacity_baseline`. [Matched replay](../scripts/vanilla_matched_evaluation.py) uses the original capacity checkpoint at 60K, matched inference seeds, and archived E1/E2 comparison inputs. |
| CVAE | [Final-run launcher](../experiments/cis5180_final/control.py) with the [CVAE seed-0 config](../runs/CIS5180_final_20261118_020617_812125/configs/cvae_seed0.json) and corresponding seed 1/2 configs. [Three-seed evaluator](../runs/CIS5180_CVAE16K_three_seed_evaluation_20261118_164430/evaluate_gpu.py) uses prior draws and selected updates 50K/60K/60K. |
| Deterministic PCN | [Ablation launcher](../experiments/cis5180_ablations/runner.py) and [control configs](../runs/CIS5180_CVAE_ablations_20261119/configs/). All three selected updates are 60K. |
| FM + RFNet | [Final-run launcher](../experiments/cis5180_final/control.py), [FM config](../runs/CIS5180_final_20261118_020617_812125/configs/fm_seed0.json), [RFNet config](../runs/CIS5180_final_20261118_020617_812125/configs/rfnet_seed0.json), and [paired evaluation source](../runs/CIS5180_FM_RFNet16K_final_evaluation_20261119/infer_gpu.py). FM trained for 60K updates. Its selected 50K state generated the refiner training inputs. RFNet trained for 120K updates. |

The [common 16K CLI](../scripts/cis5180_16k.py) can prepare targets, train, generate the coarse cache, and evaluate. Its [default settings](../experiments/cis5180_16k/defaults.json) are pilot settings. Use the resolved configs and documented schedule for the full experiment. The [runtime source manifest](../experiments/cis5180_16k/source_manifest.json) covers 43 files, including shared helpers whose names refer to earlier experiments.

## Assets and replay scope

- **From this checkout:** inspect the frozen metrics and configurations, render the six normalized real-world cases, run CPU KDE on supplied XYZ, or score compatible saved prediction records against independently obtained validation data.
- **For pretrained inference:** use the selected [portable inference bundles](MODEL_INFERENCE_API.md#reference-bundles). Multi-seed evaluation needs the additional original states. Original checkpoint replay still requires the hash-bound configs, receipts, and paired FM cache manifest.
- **For historical and full-pipeline replay:** the archived run scripts refer to original run paths, cached predictions and FPS targets, and historical checkpoints and diagnostics. Use an isolated writable run copy with those inputs available. The saved config digests cover the original paths and must remain intact. The full off-cluster workflow has not been validated.
- **For photographs to partials:** see the [reconstruction guide](../colmap/README.md) for permissions, dependencies, and commands. The released cases support re-rendering and inspection independently of image access.

## Export the reference models

The [exporter](../scripts/export_pretrained.py) accepts the original final run root, the verified CVAE inference bundle, and a fresh output directory outside the checkout. It forces a CPU backend, restores one model state at a time, and verifies the original state against its checkpoint receipt. Use the pinned environment and bound wall time and CPU parallelism. The exporter reads the generated coarse manifest for pairing, while the coarse arrays and optimizer states stay in the archive. The public archives are checksummed separately and require redistribution clearance.
