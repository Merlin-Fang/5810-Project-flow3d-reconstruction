"""Atomic, resumable per-observation sources and verified target permutations."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from data_processing.splits import stable_rng
from .matching import validate_permutation


def canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def generation_seed(config, split, object_id, view, seed_index=0):
    # Disjoint namespaces remain disjoint regardless of object evaluation order.
    if split not in {"train", "val"}:
        raise ValueError("refinement cache uses only official train/val splits")
    base = (config.refinement_cache.train_seed if split == "train"
            else config.refinement_cache.validation_seed)
    payload = canonical([base, split, object_id, int(view), int(seed_index)])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "little")


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(canonical(payload) + "\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class RefinementCache:
    def __init__(self, config, dataset, checkpoint_identity, *, create=False):
        self.config, self.dataset = config, dataset
        root = Path(__file__).resolve().parents[3]
        code_digest = hashlib.sha256()
        for relative in ("models/ca_enc_fm.py", "models/transenc_fm.py", "models/coupling.py", "models/utils.py",
                         "data_processing/batching.py", "src/flow3d/refinement/cache.py",
                         "src/flow3d/refinement/matching.py", "src/flow3d/refinement/stage_one.py",
                         "src/flow3d/evaluation/evaluate.py", "scripts/refine.py"):
            code_digest.update((root / relative).read_bytes())
        self.manifest = {"schema_version": 1, "checkpoint": checkpoint_identity,
                         "data_fingerprint": dataset.manifest["fingerprint"],
                         "code_sha256": code_digest.hexdigest(),
                         "packages": {name: importlib.metadata.version(name)
                                      for name in ("jax", "jaxlib", "flax", "numpy", "scipy")},
                         "coordinates": "as_released", "n_points": int(config.n_target_points),
                         "sampler": {"method": "euler", "steps": int(config.stage_one.num_integration_steps),
                                     "input_pad_width": int(config.input_pad_width)},
                         "matching": config.matching.to_dict(),
                         "seeds_per_observation": int(config.refinement_cache.seeds_per_observation),
                         "train_seed": int(config.refinement_cache.train_seed),
                         "validation_seed": int(config.refinement_cache.validation_seed)}
        self.identity = hashlib.sha256(canonical(self.manifest).encode()).hexdigest()
        # Incompatible settings get a distinct directory; an existing manifest
        # is still verified rather than trusting the directory name alone.
        self.path = Path(config.refinement_cache.root).expanduser().resolve() / self.identity[:20]
        path = self.path / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != self.manifest:
                raise ValueError("incompatible refinement cache manifest")
        elif create:
            _atomic_json(path, self.manifest)
        else:
            raise FileNotFoundError(f"cache missing: {path}; run scripts/refine.py cache first")

    def entry_metadata(self, split, object_id, view, seed_index):
        return {"cache_identity": self.identity, "split": split, "object_id": object_id,
                "view": int(view), "seed_index": int(seed_index),
                "generation_seed": generation_seed(self.config, split, object_id, view, seed_index)}

    def entry_path(self, split, object_id, view, seed_index=0):
        metadata = self.entry_metadata(split, object_id, view, seed_index)
        key = hashlib.sha256(canonical(metadata).encode()).hexdigest()
        return self.path / split / key[:2] / f"{key}.npz"

    def _validate_arrays(self, source, permutation):
        if (source.shape != (self.manifest["n_points"], 3) or source.dtype != np.float32
                or not np.isfinite(source).all()):
            raise ValueError("incomplete or invalid refinement source cloud")
        validate_permutation(permutation, len(source))

    @staticmethod
    def _checksum(source, permutation):
        digest = hashlib.sha256(source.tobytes(order="C"))
        digest.update(permutation.tobytes(order="C"))
        return digest.hexdigest()

    def load(self, split, object_id, view, seed_index=0):
        path = self.entry_path(split, object_id, view, seed_index)
        try:
            with np.load(path, allow_pickle=False) as entry:
                source, permutation = entry["source"], entry["permutation"]
                metadata, statistics = json.loads(str(entry["metadata"])), json.loads(str(entry["statistics"]))
            expected = self.entry_metadata(split, object_id, view, seed_index)
            if metadata != {**expected, "array_sha256": self._checksum(source, permutation)}:
                raise ValueError("cache metadata/checksum mismatch")
            self._validate_arrays(source, permutation)
            if not statistics.get("valid_permutation"):
                raise ValueError("cache entry lacks valid matching statistics")
            return source, permutation, statistics
        except FileNotFoundError:
            raise
        except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile) as error:
            raise ValueError(f"rejecting corrupt/incomplete cache entry: {path}: {error}") from error

    def save(self, split, object_id, view, seed_index, source, permutation, statistics):
        source = np.asarray(source, dtype=np.float32)
        validate_permutation(permutation, len(source))
        permutation = np.asarray(permutation, dtype=np.int32)
        self._validate_arrays(source, permutation)
        if not statistics.get("valid_permutation"):
            raise ValueError("matching statistics must confirm assignment validity")
        path = self.entry_path(split, object_id, view, seed_index)
        metadata = {**self.entry_metadata(split, object_id, view, seed_index),
                    "array_sha256": self._checksum(source, permutation)}
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            try:
                np.savez(f, source=source, permutation=permutation,
                         metadata=np.array(canonical(metadata)), statistics=np.array(canonical(statistics)))
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def training_entries(self):
        return [(p["object_id"], p["view"], s) for p in self.dataset.pairs["train"]
                for s in range(self.config.refinement_cache.seeds_per_observation)]

    def require_complete(self):
        complete = self.path / "complete.json"
        expected = {"cache_identity": self.identity, "entries": len(self.training_entries())}
        if not complete.exists() or json.loads(complete.read_text()) != expected:
            raise ValueError("training cache is incomplete; finish scripts/refine.py cache first")
        # Validate every entry before creating a training run or applying updates.
        for object_id, view, seed_index in self.training_entries():
            self.load("train", object_id, view, seed_index)

    def mark_complete(self):
        for object_id, view, seed_index in self.training_entries():
            self.load("train", object_id, view, seed_index)
        _atomic_json(self.path / "complete.json", {
            "cache_identity": self.identity, "entries": len(self.training_entries())})

    def iter_epoch(self, epoch, *, batch_size, start_batch=0):
        from data_processing.batching import batch_to_model_arrays
        entries = self.training_entries()
        order = stable_rng(self.dataset.train_seed, "refinement_epoch_order", epoch).permutation(len(entries))
        for start in range(start_batch * batch_size, len(order), batch_size):
            selected = [entries[i] for i in order[start:start + batch_size]]
            batch = self.dataset.batch("train", [(obj, view) for obj, view, _ in selected])
            observations, mask, targets = batch_to_model_arrays(batch, width=self.config.input_pad_width)
            sources, reordered = [], []
            for index, (obj, view, seed_index) in enumerate(selected):
                source, permutation, _ = self.load("train", obj, view, seed_index)
                sources.append(source)
                reordered.append(targets[index, permutation])
            yield batch, (observations, mask, np.stack(reordered), np.stack(sources))
