"""Object identity, official split metadata, and reproducible pair ordering."""

import hashlib
import json
from pathlib import Path

import numpy as np

CAR_CATEGORY = "02958343"
SPLITS = ("train", "val", "test")
CAR_COUNTS = {"train": 5677, "val": 100, "test": 150}


def canonical_id(value, category=CAR_CATEGORY):
    """Unify PCN's category/model and category_model record IDs."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    value = str(value).strip()
    if value.endswith((".pcd", ".npy")):
        value = value.rsplit(".", 1)[0]
    if "/" in value:
        parts = value.split("/")
        if len(parts) != 2:
            raise ValueError(f"invalid object ID: {value!r}")
        cat, model = parts
    elif len(value) > 9 and value[:8].isdigit() and value[8] == "_":
        cat, model = value[:8], value[9:]
    else:
        cat, model = category, value
    if len(cat) != 8 or not cat.isdigit() or not model or model in {".", ".."}:
        raise ValueError(f"invalid object ID: {value!r}")
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in model):
        raise ValueError(f"invalid object ID: {value!r}")
    return f"{cat}/{model}"


def validate_splits(split_ids, *, required_splits=SPLITS):
    if set(split_ids) != set(required_splits):
        raise ValueError("must provide every requested official split's object IDs")
    sets = {}
    for split in required_splits:
        ids = list(split_ids[split])
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"{split}: empty split or duplicate object IDs")
        sets[split] = set(ids)
    for i, left in enumerate(required_splits):
        for right in required_splits[i + 1:]:
            overlap = sets[left] & sets[right]
            if overlap:
                raise ValueError(f"object leakage between {left} and {right}: {sorted(overlap)[:5]}")


def read_split_list(path, category=CAR_CATEGORY):
    ids = [canonical_id(line, category) for line in Path(path).read_text().splitlines()
           if line.strip()]
    return sorted(x for x in ids if x.split("/")[0] == category)


def read_split_metadata(path, category=CAR_CATEGORY):
    """Read the category/ID lists in PoinTr's PCN.json without loading geometry."""
    entries = json.loads(Path(path).read_text())
    entry = next((x for x in entries if x["taxonomy_id"] == category), None)
    if entry is None:
        raise ValueError(f"category {category} absent from {path}")
    result = {s: sorted(canonical_id(x, category) for x in entry[s]) for s in SPLITS}
    validate_splits(result)
    return result


def stable_rng(seed, *identifiers):
    """Explicit, process-independent draws; no Python hash or mutable RNG stream."""
    payload = json.dumps([int(seed), *identifiers], separators=(",", ":"))
    digest = hashlib.sha256(payload.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))
