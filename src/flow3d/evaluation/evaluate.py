"""Fixed-seed evaluation on official validation pairs; no training RNG changes."""

import hashlib
import json
import jax
import numpy as np
from flax import nnx

from data_processing.batching import batch_to_model_arrays
from models import sample
from .metrics import chamfer_distance


@nnx.jit
def encode(model, observations, mask):
    return model.encoder(observations, mask=mask)


def validation_ids(dataset, count):
    if not 1 <= count <= len(dataset.val_ids):
        raise ValueError("eval_n_clouds exceeds the validation split")
    indices = np.linspace(0, len(dataset.val_ids) - 1, count, dtype=int)
    return tuple(dataset.val_ids[i] for i in indices)


def evaluation_key(config, object_id, index, *, seed=None):
    seed = config.eval_seed if seed is None else seed
    if config.get("eval_seed_protocol") == "object_hash_v1":
        payload = json.dumps([int(seed), "val", object_id, 0], separators=(",", ":"))
        seed = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "little")
        return jax.random.key(seed)
    return jax.random.fold_in(jax.random.key(seed), index)


def evaluate_validation(model, config, dataset, object_ids):
    records, first_prediction = [], None
    for index, object_id in enumerate(object_ids):
        batch = dataset.batch("val", [(object_id, 0)])
        observations, mask, _ = batch_to_model_arrays(batch, width=config.input_pad_width)
        conditioning = encode(model, jax.device_put(observations), jax.device_put(mask))[0]
        key = evaluation_key(config, object_id, index)
        prediction = np.asarray(jax.device_get(sample(model, config, conditioning, key, 16384)))
        if prediction.shape != (16384, 3) or not np.isfinite(prediction).all():
            raise FloatingPointError("ODE sampling produced invalid points")
        record = {"object_id": object_id, "view": 0, **chamfer_distance(prediction, batch.targets[0])}
        records.append(record)
        if first_prediction is None:
            first_prediction = prediction
    metrics = {name: float(np.mean([record[name] for record in records]))
               for name in ("chamfer_l1", "chamfer_l2", "prediction_to_target", "target_to_prediction")}
    metrics["n_clouds"] = len(records)
    return metrics, records, first_prediction
