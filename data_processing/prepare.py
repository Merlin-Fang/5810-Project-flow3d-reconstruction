"""Store released PCN partial/complete pairs without altering their geometry."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np

from .splits import CAR_CATEGORY, CAR_COUNTS, SPLITS, canonical_id, validate_splits

SCHEMA_VERSION = 2
DATASET_VERSION = "cars_official_v1"
PROTOCOL = "released_pcn_partial_complete"
VIEWS_PER_OBJECT = {"train": 8, "val": 1, "test": 1}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lzf_decode(data, expected_size):
    """PCD binary_compressed payloads use LZF, including overlapping back references."""
    out = bytearray()
    pos = 0
    while pos < len(data):
        ctrl = data[pos]
        pos += 1
        if ctrl < 32:
            length = ctrl + 1
            if pos + length > len(data):
                raise ValueError("truncated LZF literal")
            out.extend(data[pos:pos + length])
            pos += length
        else:
            length = ctrl >> 5
            if length == 7:
                if pos >= len(data):
                    raise ValueError("truncated LZF length")
                length += data[pos]
                pos += 1
            if pos >= len(data):
                raise ValueError("truncated LZF reference")
            ref = len(out) - ((ctrl & 31) << 8) - data[pos] - 1
            pos += 1
            if ref < 0:
                raise ValueError("invalid LZF reference")
            for _ in range(length + 2):
                out.append(out[ref])
                ref += 1
        if len(out) > expected_size:
            raise ValueError("LZF payload exceeds declared size")
    if len(out) != expected_size:
        raise ValueError("LZF payload size does not match header")
    return bytes(out)


def read_pcd(path):
    """Read XYZ from ASCII, binary, or binary_compressed PCD without Open3D."""
    with Path(path).open("rb") as stream:
        header = {}
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError(f"{path}: missing PCD DATA header")
            line = raw.decode("ascii").strip()
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                break
        fields = header.get("FIELDS", header.get("FIELD", []))
        sizes = list(map(int, header["SIZE"]))
        types = header["TYPE"]
        counts = list(map(int, header.get("COUNT", ["1"] * len(fields))))
        if not len(fields) == len(sizes) == len(types) == len(counts):
            raise ValueError(f"{path}: inconsistent PCD field header")
        if len(set(fields)) != len(fields) or any(c <= 0 for c in counts):
            raise ValueError(f"{path}: duplicate fields or invalid COUNT")
        if not all(axis in fields and counts[fields.index(axis)] == 1 for axis in "xyz"):
            raise ValueError(f"{path}: scalar x, y, z fields required")
        n = int(header.get("POINTS", [str(int(header["WIDTH"][0]) * int(header.get("HEIGHT", ["1"])[0]))])[0])
        if n <= 0:
            raise ValueError(f"{path}: empty PCD cloud")
        dtype_fields = []
        for name, kind, size, count in zip(fields, types, sizes, counts):
            if kind not in {"F", "I", "U"} or size not in {1, 2, 4, 8} or (kind == "F" and size not in {4, 8}):
                raise ValueError(f"{path}: unsupported PCD type {kind}{size}")
            dtype_fields.append((name, np.dtype(f"<{kind.lower()}{size}"), (count,)))
        dtype = np.dtype(dtype_fields)
        mode = header["DATA"][0].lower()
        if mode == "ascii":
            values = np.loadtxt(stream, dtype=np.float64, ndmin=2)
            if values.shape != (n, sum(counts)):
                raise ValueError(f"{path}: ASCII data shape does not match header")
            offsets = np.cumsum([0] + counts[:-1])
            xyz = np.column_stack([values[:, offsets[fields.index(axis)]] for axis in "xyz"])
        elif mode == "binary":
            payload = stream.read()
            if len(payload) != n * dtype.itemsize:
                raise ValueError(f"{path}: binary data size does not match header")
            values = np.frombuffer(payload, dtype=dtype, count=n)
            xyz = np.column_stack([values[axis][:, 0] for axis in "xyz"])
        elif mode == "binary_compressed":
            lengths = stream.read(8)
            if len(lengths) != 8:
                raise ValueError(f"{path}: truncated compressed header")
            packed_size, unpacked_size = struct.unpack("<II", lengths)
            if unpacked_size != n * dtype.itemsize:
                raise ValueError(f"{path}: uncompressed size does not match header")
            packed = stream.read()
            if len(packed) != packed_size:
                raise ValueError(f"{path}: compressed size does not match header")
            payload = _lzf_decode(packed, unpacked_size)
            columns, offset = {}, 0
            for name, kind, size, count in zip(fields, types, sizes, counts):
                field_size = n * size * count
                columns[name] = np.frombuffer(payload[offset:offset + field_size],
                                             dtype=f"<{kind.lower()}{size}").reshape(n, count)
                offset += field_size
            xyz = np.column_stack([columns[axis][:, 0] for axis in "xyz"])
        else:
            raise ValueError(f"{path}: unsupported PCD DATA mode {mode}")
    return np.asarray(xyz, dtype=np.float32)


@dataclass(frozen=True)
class Source:
    complete_dir: Path
    partial_dir: Path


def _point_count(path):
    """Read a PCD header to allocate ragged storage without loading all scans."""
    with Path(path).open("rb") as stream:
        while line := stream.readline():
            fields = line.decode("ascii").strip().split()
            if fields and fields[0].upper() == "POINTS":
                count = int(fields[1])
                if count <= 0:
                    raise ValueError(f"{path}: empty partial cloud")
                return count
            if fields and fields[0].upper() == "DATA":
                break
    raise ValueError(f"{path}: missing POINTS header")


def _source_index(source, ids, split):
    """Require exactly the published object IDs and every supplied camera view."""
    complete_root = Path(source.complete_dir).resolve()
    partial_root = Path(source.partial_dir).resolve()
    for root in (complete_root, partial_root):
        if not root.is_dir():
            raise FileNotFoundError(f"{split}: missing source directory: {root}")
    complete = {}
    for path in sorted(complete_root.rglob("*.pcd")):
        # Sources may contain other categories; only the requested car subset is used.
        if path.parent.name != CAR_CATEGORY:
            continue
        object_id = canonical_id(path.stem)
        if object_id in complete:
            raise ValueError(f"{split}: duplicate complete cloud: {object_id}")
        complete[object_id] = path
    partial = {}
    for path in sorted(partial_root.rglob("*.pcd")):
        if path.parent.parent.name != CAR_CATEGORY:
            continue
        object_id = canonical_id(path.parent.name)
        if path.stem not in {f"{v:02d}" for v in range(VIEWS_PER_OBJECT[split])}:
            raise ValueError(f"{split}/{object_id}: unexpected view {path.stem}")
        pair = (object_id, int(path.stem))
        if pair in partial:
            raise ValueError(f"{split}: duplicate partial cloud: {pair}")
        partial[pair] = path
    expected = {(object_id, view) for object_id in ids
                for view in range(VIEWS_PER_OBJECT[split])}
    if set(complete) != set(ids):
        raise ValueError(f"{split}: complete clouds disagree with official split; "
                         f"missing={sorted(set(ids) - set(complete))[:5]}, "
                         f"unexpected={sorted(set(complete) - set(ids))[:5]}")
    if set(partial) != expected:
        raise ValueError(f"{split}: missing or unexpected released partial views; "
                         f"missing={sorted(expected - set(partial))[:5]}, "
                         f"unexpected={sorted(set(partial) - expected)[:5]}")
    return complete, partial


def prepare_dataset(sources, split_ids, output, *, n_gt_points=16384,
                    require_official_counts=True, metadata_paths=()):
    """Publish exact float32 XYZ copies, full targets, and all native partial views.

    Partial scans have variable lengths: a flat array and offsets retain every point
    in source order. The complete target is stored once per object. No normalization,
    subsampling, noise, padding, or synthesized observations occurs here.
    """
    split_ids = {s: sorted(split_ids[s]) for s in SPLITS}
    validate_splits(split_ids)
    if set(sources) != set(SPLITS):
        raise ValueError("train, val, and test paired sources are required")
    if n_gt_points != 16384:
        raise ValueError("PCN complete targets must retain all 16,384 released points")
    if any(x.split("/")[0] != CAR_CATEGORY for ids in split_ids.values() for x in ids):
        raise ValueError("split IDs contain another category")
    if require_official_counts and {s: len(split_ids[s]) for s in SPLITS} != CAR_COUNTS:
        raise ValueError(f"expected full official car split counts {CAR_COUNTS}")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"prepared dataset already exists: {output}; choose a new version")
    # Validate pair coverage before creating any prepared artifacts.
    indices = {s: _source_index(sources[s], split_ids[s], s) for s in SPLITS}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    fingerprints, records, statistics = {}, {}, {}
    try:
        for split in SPLITS:
            ids = split_ids[split]
            complete, partial = indices[split]
            keys = [(object_id, view) for object_id in ids
                    for view in range(VIEWS_PER_OBJECT[split])]
            lengths = np.array([_point_count(partial[k]) for k in keys], dtype=np.int64)
            offsets = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(lengths)))
            targets = np.lib.format.open_memmap(staging / f"{split}_complete.npy", mode="w+",
                                               dtype=np.float32, shape=(len(ids), n_gt_points, 3))
            observations = np.lib.format.open_memmap(staging / f"{split}_partial.npy", mode="w+",
                                                    dtype=np.float32, shape=(int(offsets[-1]), 3))
            for row, object_id in enumerate(ids):
                path = complete[object_id]
                cloud = read_pcd(path)
                if cloud.shape != (n_gt_points, 3) or not np.isfinite(cloud).all():
                    raise ValueError(f"{split}/{object_id}: invalid complete target {cloud.shape}")
                targets[row] = cloud
                fingerprints[str(path)] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            pairs = []
            for row, (object_id, view) in enumerate(keys):
                path = partial[object_id, view]
                cloud = read_pcd(path)
                if cloud.shape != (int(lengths[row]), 3) or not np.isfinite(cloud).all():
                    raise ValueError(f"{split}/{object_id}/{view:02d}: invalid partial coordinates")
                observations[offsets[row]:offsets[row + 1]] = cloud
                fingerprints[str(path)] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
                pairs.append({"object_id": object_id, "view": view,
                              "partial_source": str(path),
                              "complete_source": str(complete[object_id])})
            targets.flush()
            observations.flush()
            del targets, observations
            np.save(staging / f"{split}_offsets.npy", offsets, allow_pickle=False)
            (staging / f"{split}_ids.json").write_text(json.dumps(ids, indent=2) + "\n")
            (staging / f"{split}_pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")
            records[split] = len(keys)
            statistics[split] = {"min": int(lengths.min()), "median": float(np.median(lengths)),
                                 "max": int(lengths.max()), "total": int(lengths.sum())}
            print(f"{split}: {len(ids):,} objects, {len(keys):,} released partial/complete pairs", flush=True)
        for path in metadata_paths:
            path = Path(path).resolve()
            fingerprints[str(path)] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        file_hashes = {p.name: sha256_file(p) for p in sorted(staging.iterdir())}
        fingerprint = hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()
        manifest = {
            "schema_version": SCHEMA_VERSION, "protocol": PROTOCOL,
            "category": CAR_CATEGORY, "dtype": "float32", "n_gt_points": n_gt_points,
            "counts": {s: len(split_ids[s]) for s in SPLITS}, "pair_counts": records,
            "views_per_object": VIEWS_PER_OBJECT, "partial_point_counts": statistics,
            "official_counts": require_official_counts, "coordinates": "as_released",
            "observation_source": "released_partial_pcd", "point_selection": "none",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "sources": {s: {"complete_dir": str(Path(sources[s].complete_dir).resolve()),
                             "partial_dir": str(Path(sources[s].partial_dir).resolve())} for s in SPLITS},
            "source_files": fingerprints, "prepared_files": file_hashes, "fingerprint": fingerprint,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(staging)
        raise
