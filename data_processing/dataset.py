"""Memory-mapped released PCN partial scans and their complete targets."""

from dataclasses import dataclass
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from .prepare import PROTOCOL, SCHEMA_VERSION, VIEWS_PER_OBJECT, sha256_file
from .splits import SPLITS, stable_rng, validate_splits


def data_root():
    return Path(os.environ.get("FLOW3D_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser().resolve()


def protect_official_test_split(root):
    """Fail closed on test-file opens under this dataset root in E1 processes."""
    root = Path(root).expanduser().resolve()
    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).absolute()
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            return
        if any(part == "test" or part.startswith("test_") for part in parts):
            raise PermissionError("E1 must not access the official test split")
    sys.addaudithook(guard)


@dataclass(frozen=True)
class Example:
    observation: np.ndarray
    target: np.ndarray
    object_id: str
    split: str
    view: int
    metadata: dict

    @property
    def ground_truth(self):
        return self.target


@dataclass(frozen=True)
class Batch:
    # PCN's packed convention: [1, sum(npts), 3] plus per-example lengths.
    observations: np.ndarray
    observation_lengths: np.ndarray
    targets: np.ndarray
    object_ids: tuple[str, ...]
    views: tuple[int, ...]
    metadata: tuple[dict, ...]

    def as_jax(self):
        """Return packed scans, lengths, full targets; retain provenance on CPU.

        A model consuming packed scans must use lengths to separate examples.
        The transferred flower trainer does not implement that interface yet.
        """
        import jax
        return tuple(jax.device_put(x) for x in
                     (self.observations, self.observation_lengths, self.targets))


class PointCloudDataset:
    def __init__(self, prepared_dir, *, train_seed=0, verify=False, splits=SPLITS):
        splits = tuple(splits)
        if not splits or len(set(splits)) != len(splits) or not set(splits) <= set(SPLITS):
            raise ValueError("splits must be a nonempty, unique selection of official splits")
        self.path = Path(prepared_dir).expanduser().resolve()
        manifest_path = self.path / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"released paired data not found: {manifest_path}; "
                                    "run data_processing/download_data.py --archive ShapeNetCompletion.zip")
        self.manifest = json.loads(manifest_path.read_text())
        if (self.manifest.get("schema_version") != SCHEMA_VERSION
                or self.manifest.get("protocol") != PROTOCOL
                or self.manifest.get("coordinates") != "as_released"
                or self.manifest.get("observation_source") != "released_partial_pcd"
                or self.manifest.get("point_selection") != "none"):
            raise ValueError("dataset is not the released partial/complete protocol; reprepare from both source folders")
        if self.manifest.get("n_gt_points") != 16384:
            raise ValueError("PCN targets must contain all 16,384 released points")
        self.ids = {s: tuple(json.loads((self.path / f"{s}_ids.json").read_text())) for s in splits}
        validate_splits(self.ids, required_splits=splits)
        self.points = {s: np.load(self.path / f"{s}_complete.npy", mmap_mode="r", allow_pickle=False)
                       for s in splits}
        self.partial = {s: np.load(self.path / f"{s}_partial.npy", mmap_mode="r", allow_pickle=False)
                        for s in splits}
        self.offsets = {s: np.load(self.path / f"{s}_offsets.npy", mmap_mode="r", allow_pickle=False)
                        for s in splits}
        self.pairs = {s: json.loads((self.path / f"{s}_pairs.json").read_text()) for s in splits}
        self._rows = {s: {x: i for i, x in enumerate(self.ids[s])} for s in splits}
        self._pair_rows = {}
        for split in splits:
            n_objects = len(self.ids[split])
            n_pairs = n_objects * VIEWS_PER_OBJECT[split]
            offsets = self.offsets[split]
            if (self.manifest["counts"][split] != n_objects
                    or self.manifest["pair_counts"][split] != n_pairs
                    or self.points[split].shape != (n_objects, 16384, 3)
                    or self.points[split].dtype != np.float32
                    or self.partial[split].ndim != 2 or self.partial[split].shape[1] != 3
                    or self.partial[split].dtype != np.float32
                    or offsets.dtype != np.int64 or offsets.shape != (n_pairs + 1,)
                    or offsets[0] != 0 or offsets[-1] != len(self.partial[split])
                    or np.any(np.diff(offsets) <= 0)
                    or len(self.pairs[split]) != n_pairs):
                raise ValueError(f"{split}: arrays disagree with paired-data manifest")
            expected = [(x, v) for x in self.ids[split] for v in range(VIEWS_PER_OBJECT[split])]
            actual = [(p["object_id"], p["view"]) for p in self.pairs[split]]
            if actual != expected:
                raise ValueError(f"{split}: missing, duplicated, or misordered released pairs")
            self._pair_rows[split] = {key: row for row, key in enumerate(actual)}
        if verify:
            hashes = self.manifest["prepared_files"]
            expected = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            if expected != self.manifest["fingerprint"]:
                raise ValueError("invalid prepared-data fingerprint")
            for name, expected_hash in hashes.items():
                if name.split("_", 1)[0] not in splits:
                    continue
                if Path(name).name != name or sha256_file(self.path / name) != expected_hash:
                    raise ValueError(f"prepared-data checksum mismatch: {name}")
        self.train_seed = int(train_seed)
        self.train_ids, self.val_ids, self.test_ids = (self.ids.get(s, ()) for s in SPLITS)

    @classmethod
    def build(cls, config):
        path = Path(config.data_root) / "pcn" / "processed" / config.dataset_version
        return cls(path, train_seed=config.seed, verify=config.get("verify_data", False),
                   splits=config.get("data_splits", SPLITS))

    def ground_truth(self, split, object_id):
        if split not in SPLITS or object_id not in self._rows[split]:
            raise KeyError(f"object {object_id!r} is not in {split!r}")
        return self.points[split][self._rows[split][object_id]]

    def example(self, split, object_id, *, view=0):
        """Return the source scan and entire target, in released point order."""
        target = self.ground_truth(split, object_id)
        try:
            row = self._pair_rows[split][object_id, view]
        except KeyError as exc:
            raise KeyError(f"no released view {view!r} for {split}/{object_id}") from exc
        start, end = self.offsets[split][row:row + 2]
        observation = self.partial[split][start:end]
        metadata = {**self.pairs[split][row], "split": split,
                    "n_observed": len(observation), "n_target": len(target),
                    "coordinates": "as_released", "point_selection": "none",
                    "data_fingerprint": self.manifest["fingerprint"]}
        return Example(observation, target, object_id, split, view, metadata)

    def batch(self, split, pairs):
        """Pairs are (object_id, released_view_index), never generated observations."""
        examples = [self.example(split, object_id, view=view) for object_id, view in pairs]
        if not examples:
            raise ValueError("cannot construct an empty batch")
        return Batch(np.concatenate([x.observation for x in examples])[None],
                     np.array([len(x.observation) for x in examples], dtype=np.int32),
                     np.stack([x.target for x in examples]),
                     tuple(x.object_id for x in examples), tuple(x.view for x in examples),
                     tuple(x.metadata for x in examples))

    def iter_epoch(self, epoch, *, batch_size=8, start_batch=0):
        """Visit every supplied training view once; shuffle pair order only.

        Epoch/start_batch identify deterministic resume positions. The final batch
        retains remaining records rather than duplicating or dropping them.
        """
        if epoch < 0 or batch_size <= 0 or start_batch < 0:
            raise ValueError("epoch/start_batch must be nonnegative and batch_size positive")
        pairs = [(p["object_id"], p["view"]) for p in self.pairs["train"]]
        order = stable_rng(self.train_seed, "epoch_order", epoch).permutation(len(pairs))
        for start in range(start_batch * batch_size, len(order), batch_size):
            yield self.batch("train", [pairs[i] for i in order[start:start + batch_size]])

    def iter_split(self, split, *, batch_size=8):
        if split not in {"val", "test"} or batch_size <= 0:
            raise ValueError("iter_split requires val/test and a positive batch_size")
        pairs = [(x, 0) for x in self.ids[split]]
        for start in range(0, len(pairs), batch_size):
            yield self.batch(split, pairs[start:start + batch_size])
