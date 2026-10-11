"""Extract released partial AND complete PCN car clouds, then prepare their pairs.

The local ShapeNetCompletion.zip supplies all three splits. No LMDB download and
no generation of observations is needed. Run from the repository root.
"""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import urllib.request
import zipfile
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data_processing.dataset import PointCloudDataset, data_root
from data_processing.prepare import DATASET_VERSION
from data_processing.splits import CAR_CATEGORY, CAR_COUNTS, SPLITS, canonical_id, read_split_metadata

METADATA_URL = "https://raw.githubusercontent.com/yuxumin/PoinTr/master/data/PCN/PCN.json"


def ensure_metadata(raw_root):
    path = Path(raw_root) / "PCN.json"
    if not path.exists():
        raw_root.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.part")
        with urllib.request.urlopen(METADATA_URL, timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        read_split_metadata(temporary)
        temporary.replace(path)
    ids = read_split_metadata(path)
    if {s: len(ids[s]) for s in SPLITS} != CAR_COUNTS:
        raise ValueError("published PCN car metadata has unexpected split counts")
    for split, filename in {"train": "train.list", "val": "valid.list", "test": "test.list"}.items():
        (raw_root / filename).write_text("\n".join(ids[split]) + "\n")
    return path


def car_member(name):
    """Map archive members to raw split/type/category paths; reject unsafe names."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"unsafe archive member: {name}")
    parts = path.parts
    for i, part in enumerate(parts):
        split = "val" if part == "valid" else part
        if (split not in SPLITS or i + 3 >= len(parts)
                or parts[i + 1] not in {"complete", "partial"}
                or parts[i + 2] != CAR_CATEGORY):
            continue
        kind, tail = parts[i + 1], parts[i + 3:]
        if kind == "complete" and len(tail) == 1 and tail[0].endswith(".pcd"):
            canonical_id(Path(tail[0]).stem)
        elif kind == "partial" and len(tail) == 2 and tail[1].endswith(".pcd"):
            canonical_id(tail[0])
            if len(Path(tail[1]).stem) != 2 or not Path(tail[1]).stem.isdigit():
                raise ValueError(f"invalid partial-view filename: {name}")
        else:
            continue
        return Path(split, kind, CAR_CATEGORY, *tail)
    return None


def _crc32(path):
    crc = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xffffffff


def extract_car_clouds(archive, raw_root):
    """Keep every native car view. Reused files must match archive size and CRC."""
    raw_root = Path(raw_root).resolve()
    counts = {s: {"complete": 0, "partial": 0} for s in SPLITS}
    with zipfile.ZipFile(archive) as release:
        selected, seen = [], set()
        for info in release.infolist():
            if info.is_dir():
                continue
            relative = car_member(info.filename)
            if relative is None:
                continue
            if relative in seen:
                raise ValueError(f"duplicate archive destination: {relative}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"archive symlink is not supported: {info.filename}")
            seen.add(relative)
            selected.append((info, relative))
            counts[relative.parts[0]][relative.parts[1]] += 1
        expected = {s: {"complete": CAR_COUNTS[s],
                        "partial": CAR_COUNTS[s] * (8 if s == "train" else 1)} for s in SPLITS}
        if counts != expected:
            raise ValueError(f"archive lacks the full released car pairs: got {counts}; expected {expected}")
        print(f"Extracting released car pairs: {counts}", flush=True)
        for index, (info, relative) in enumerate(selected, 1):
            destination = raw_root / relative
            if not (destination.is_file() and destination.stat().st_size == info.file_size
                    and _crc32(destination) == info.CRC):
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".pcd.part")
                try:
                    with release.open(info) as source, temporary.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
            if index % 5000 == 0 or index == len(selected):
                print(f"Verified/extracted {index:,}/{len(selected):,} car PCD files", flush=True)
    return counts


def run_script(name, *arguments):
    environment = os.environ.copy()
    environment.setdefault("MPLBACKEND", "Agg")
    subprocess.run([sys.executable, str(REPO_ROOT / "data_processing" / name), *map(str, arguments)],
                   cwd=REPO_ROOT, env=environment, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", "--test-archive", type=Path, default=REPO_ROOT / "ShapeNetCompletion.zip")
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--version", default=DATASET_VERSION)
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    raw_root = args.data_root.resolve() / "pcn" / "raw"
    prepared = args.data_root.resolve() / "pcn" / "processed" / args.version
    if args.dry_run:
        print(json.dumps({"archive": str(args.archive.resolve()), "raw_root": str(raw_root),
                          "prepared": str(prepared), "extract": "released partial and complete car PCDs",
                          "new_data_downloads": [], "point_selection": "none"}, indent=2))
        return 0
    if prepared.exists():
        # Reject old synthetic datasets rather than silently reusing them.
        PointCloudDataset(prepared, verify=True)
        print(f"Reusing verified released-pair dataset: {prepared}", flush=True)
    else:
        if not args.archive.is_file():
            raise FileNotFoundError(f"local dataset archive not found: {args.archive}")
        extract_car_clouds(args.archive, raw_root)
        metadata = ensure_metadata(raw_root)
        run_script("prepare_data.py", "--data-root", args.data_root, "--version", args.version,
                   "--split-metadata", metadata)
    if not args.skip_check:
        run_script("check_data.py", "--data-root", args.data_root, "--version", args.version,
                   "--output", REPO_ROOT / "runs" / "data_inspection")
    print(f"Released PCN pairs ready: {prepared}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
