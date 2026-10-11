"""Prepare released PCN partial/complete pairs from the extracted car folders."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_processing.dataset import data_root
from data_processing.prepare import DATASET_VERSION, Source, prepare_dataset
from data_processing.splits import SPLITS, read_split_metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--version", default=DATASET_VERSION)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split-metadata", type=Path)
    args = parser.parse_args(argv)
    raw_root = args.raw_root or args.data_root / "pcn" / "raw"
    metadata = args.split_metadata or raw_root / "PCN.json"
    ids = read_split_metadata(metadata)
    sources = {s: Source(raw_root / s / "complete", raw_root / s / "partial") for s in SPLITS}
    output = args.output or args.data_root / "pcn" / "processed" / args.version
    manifest = prepare_dataset(sources, ids, output, metadata_paths=(metadata,))
    print(json.dumps({"output": str(output.resolve()), "counts": manifest["counts"],
                      "pairs": manifest["pair_counts"], "partial_points": manifest["partial_point_counts"],
                      "fingerprint": manifest["fingerprint"]}, indent=2))


if __name__ == "__main__":
    main()
