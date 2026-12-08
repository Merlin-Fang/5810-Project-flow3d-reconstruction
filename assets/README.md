# Figures

- [Pipeline](pipeline.svg), [PCN-CVAE architecture](cvae_architecture.svg), and [FM + RFNet architecture](fm_rfnet_architecture.svg) are vector exports of the existing project schematics. The SVGs preserve the source drawing at its original dimensions.
- [CD-L1 comparison](cd_l1.png) is the existing full-resolution benchmark plot. Its source data are the [five-method CSV](../runs/CIS5180_KDE16K_20261119/five_model_comparison.csv).
- [SUV completion](realworld_completion.png) is the existing full-resolution point-only rendering of the SUV side case. It shows the observed partial, KDE, frozen CVAE, and paired FM + RFNet in a shared native frame. [Source arrays and receipts](../colmap/phase3_model_compare_20261204_211335/)

- [Pickup side](pickup_side_completion.png), [pickup rear-quarter](pickup_rear_completion.png), and [USPS front-quarter](truck_front_completion.png) are the original full-resolution point-only rows. They use independent photographs to generate the partials, with one shared render camera and scale within each row. [Case index](../colmap/README.md#saved-cases)

The figure labels describe the original evaluation protocol. The six real-world cases have no complete ground truth.

| File | SHA-256 |
| --- | --- |
| `cd_l1.png` | `ff1adc54377e588446f7d17b29c8a9bf2fdb5c1f2b40166c45b57cbbe066c134` |
| `cvae_architecture.svg` | `da295a8b52cb21115e75565479c8e082d4cacddb060edaa44dac688569ede1e2` |
| `fm_rfnet_architecture.svg` | `2173a6b0322113e7cb533884594bce72530d7d01fd2e4048913e6e876ef97676` |
| `pipeline.svg` | `a246976ca1b135ffa8d4257aedc83ffc2c95604465df299ece176a0d18167709` |
| `realworld_completion.png` | `083d10e842d2054a704b9f7013754f8a1e727479980439a6d8effc36ab932df3` |
| `pickup_side_completion.png` | `d66fbcab194c14921f34b1f75259a65f124a487aa9c615e6eee4f1c0f0ddbb70` |
| `pickup_rear_completion.png` | `72be2d111f25028aa2cab8a9303651558693bd02d1c19dd8d7edad419942a42b` |
| `truck_front_completion.png` | `491780867c03bde1ec2923b10623730e2133839b511261ef3b1a8aaa597fcc1c` |
