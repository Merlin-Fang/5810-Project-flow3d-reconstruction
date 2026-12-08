# Real-world vehicle reconstruction

The pipeline explores sparse and dense multi-view reconstruction, then uses monocular geometry to supply partial point clouds to the three frozen completion models.

- **Sparse reconstruction.** COLMAP 3.13, SIFT features and guided matching registered all 13 SUV photographs in one component. The run produced 3,092 scene points and 332 silhouette-supported foreground candidates. [Configuration](phase2/sparse_2048_f8192_guided/config.json)
- **Dense stereo.** Four views at 800 px went through photometric PatchMatch and geometric refinement. Silhouette checks, depth agreement, and neighborhood filtering yielded 13,519 and 14,404 cleaned points, respectively. Both passes left major vehicle surfaces incomplete. [Photometric results](phase2/mvs_pilot_800_4views/foreground/summary.json) · [Geometric results](phase2/mvs_refine_geom_800_4views/foreground/summary.json)
- **Monocular partials.** MoGe-2 Small estimates visible geometry from one photograph at 512 × 384 with 1,200 tokens. A manual silhouette, validity checks, and neighbor filtering isolate the foreground. Landmarks and a dimension prior determine orientation, centering, and uniform scale in the native PCN frame (+X forward, +Y up). Deterministic farthest-point sampling selects 2,048 distinct observations. [MoGe implementation](phase2/tools/moge_pilot.py) · [Alignment and FPS](phase2/tools/prepare_partial.py)

The [reconstruction summary](phase2/results_final/summary.json) records the measurements. These outputs are estimated observations, and the real-world completion cases have no complete reference scans.

## Saved cases

| Input image | Frozen completion | Accepted preprocessing |
| --- | --- | --- |
| SUV side, 7279 | [Outputs](phase3_model_compare_20261204_211335/) | [Accepted input](phase2/partial_moge_7279_review_v2/) |
| SUV near-front, 7285 | [Outputs](viewpoint_extension_20261204_222441/hona_IMG_7285/completion/) | [Accepted input](viewpoint_extension_20261204_222441/hona_IMG_7285/partial/) |
| Pickup side, 7263 | [Outputs](realworld_extension_20261204_214750/pickup_IMG_7263/completion/) | [Accepted input](realworld_extension_20261204_214750/pickup_IMG_7263/partial/) |
| Pickup rear-quarter, 7258 | [Outputs](viewpoint_extension_20261204_222441/pickup_IMG_7258/completion/) | [Accepted input](viewpoint_extension_20261204_222441/pickup_IMG_7258/partial/) |
| USPS truck side, 7247 | [Outputs](realworld_extension_20261204_214750/usps_IMG_7247/completion/) | [Accepted input](realworld_extension_20261204_214750/usps_IMG_7247/partial_v2/) |
| USPS truck front-quarter, 7249 | [Outputs](viewpoint_extension_20261204_222441/usps_IMG_7249/completion/) | [Accepted input](viewpoint_extension_20261204_222441/usps_IMG_7249/partial_v2/) |

Each case includes `input_arrays.npz` with the masked batch-one observation, `input_partial.npy` with the display cloud, and `{kde,cvae,fm_rfnet}_output.npy` with three 16,384-point predictions. The receipts identify the inference seeds and checksums. The USPS cases use the reviewed `partial_v2` inputs in both runs. [Render saved outputs](../README.md#installation-and-quickstart)

## Comparing observations

These two rows use different photographs of the pickup. Within either row, all four clouds share the same rendering camera and scale.

![Pickup side-view input and frozen model completions](../assets/pickup_side_completion.png)

![Pickup rear-quarter input and frozen model completions](../assets/pickup_rear_completion.png)

The [USPS front-quarter example](../assets/truck_front_completion.png) shows a larger shape shift from the training category. Rendering a saved cloud at another angle changes only its display. An independent photograph produces a new partial, mask, landmark fit, and completion.

## Reconstruct with authorized inputs

The archived environment used CUDA-enabled COLMAP 3.13 and PyTorch 2.8.0+cu128, with [MoGe source at 925b8ed](https://github.com/microsoft/MoGe/tree/925b8ed835a7a9cdb7578ba15c658a0afc969030) and [MoGe-2 Small weights at 26b477f](https://huggingface.co/Ruicheng/moge-2-vits-normal/tree/26b477f41595707c5db6770294c0d1721e8ed4ed). Use the pinned upstream model and [inspection dependencies](requirements-inspection.txt), with SciPy from the [light stack](../team_completion/requirements-light.txt). COLMAP and MoGe stages expect the recorded cluster layout or an adapted local setup. Raw photos, full stereo workspaces, and downloaded weights require separate access.

Read the CLI help before provisioning a reconstruction run. The [sparse entrypoint](phase2/tools/sparse.py) accepts an explicit image directory and COLMAP binary. The [dense entrypoint](phase2/tools/dense.py) separates preparation, stereo, inspection, fusion, and extraction. The [MoGe](phase2/tools/moge_pilot.py), [inspection](phase2/tools/inspect_moge.py), and [partial-preparation](phase2/tools/prepare_partial.py) tools operate on separate output directories. The [frozen completion entrypoint](phase3_tools/infer_one.py) consumes the prepared observation and saved model identities. [MoGe/DINOv2 notices](phase2/licenses/MoGe_and_DINOv2_LICENSE.txt) · [Model access](../docs/MODEL_INFERENCE_API.md)

The released JSON copies omit machine-specific device identifiers, process snapshots, and cache paths. Paths in these records identify the original experiment inputs. The archived run has the original launcher configs for replay. Input arrays, transforms, and prediction arrays retain their original bytes.
