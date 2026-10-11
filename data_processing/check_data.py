"""Verify released PCN pairs and save an official-input comparison figure."""

import argparse
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from data_processing import PointCloudDataset
from data_processing.prepare import read_pcd
from data_processing.splits import SPLITS
from data_processing.visualization import plot_clouds, spacing_summary


def verify_sources(dataset, *, full=False):
    """Compare prepared coordinates and point order to the actual source PCDs."""
    checked = {"complete": 0, "partial": 0}
    for split in SPLITS:
        ids = dataset.ids[split]
        selected_ids = ids if full else [ids[i] for i in sorted({0, len(ids) // 2, len(ids) - 1})]
        for object_id in selected_ids:
            source = dataset.example(split, object_id).metadata["complete_source"]
            if not np.array_equal(dataset.ground_truth(split, object_id), read_pcd(source)):
                raise ValueError(f"{split}/{object_id}: complete target differs from source PCD")
            checked["complete"] += 1
        pairs = dataset.pairs[split]
        rows = range(len(pairs)) if full else sorted({0, len(pairs) // 2, len(pairs) - 1})
        for row in rows:
            pair = pairs[row]
            example = dataset.example(split, pair["object_id"], view=pair["view"])
            if not np.array_equal(example.observation, read_pcd(pair["partial_source"])):
                raise ValueError(f"{split}/{pair['object_id']}/{pair['view']:02d}: partial scan differs from source PCD")
            checked["partial"] += 1
        print(f"{split}: {'all' if full else 'selected'} raw source coordinates match prepared pairs exactly", flush=True)
    return checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="car_fm_main")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--output", type=Path, default=Path("runs/data_inspection"))
    parser.add_argument("--verify-source", action="store_true", help="compare every target and partial scan against its raw PCD")
    args = parser.parse_args(argv)
    config = importlib.import_module(f"configs.{args.config}").get_config()
    if args.data_root:
        config.data_root = str(args.data_root.resolve())
    if args.version:
        config.dataset_version = args.version
    config.verify_data = True
    dataset = PointCloudDataset.build(config)
    for arrays in (dataset.points, dataset.partial):
        for split, points in arrays.items():
            for start in range(0, len(points), 32 if points.ndim == 3 else 100000):
                block = points[start:start + (32 if points.ndim == 3 else 100000)]
                if not np.isfinite(block).all():
                    raise ValueError(f"{split}: non-finite released coordinates")
    source_checks = verify_sources(dataset, full=args.verify_source)
    example = dataset.example("val", dataset.val_ids[0])
    batch = next(dataset.iter_epoch(0, batch_size=config.batch_size))
    report = {"protocol": dataset.manifest["protocol"], "objects": dataset.manifest["counts"],
              "pairs": dataset.manifest["pair_counts"],
              "partial_point_counts": dataset.manifest["partial_point_counts"],
              "target_points": 16384, "point_selection": "none", "coordinates": "as_released",
              "fingerprint": dataset.manifest["fingerprint"], "source_checks": source_checks,
              "all_sources_checked": args.verify_source,
              "batch": {"packed_observations": list(batch.observations.shape),
                        "observation_lengths": batch.observation_lengths.tolist(),
                        "targets": list(batch.targets.shape)},
              "example": example.metadata,
              "spacing": {"ground_truth": spacing_summary(example.target),
                          "released_partial": spacing_summary(example.observation)}}
    args.output.mkdir(parents=True, exist_ok=True)
    figure = plot_clouds({"Released partial input (view 00)": example.observation,
                          "Released complete target": example.target}, title=example.object_id)
    figure.savefig(args.output / "example.png", dpi=150)
    import matplotlib.pyplot as plt
    plt.close(figure)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
