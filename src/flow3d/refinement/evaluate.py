"""Paired full-cloud cascade evaluation; inference never consumes ground truth."""

import time

import jax
import numpy as np

from data_processing.batching import batch_to_model_arrays
from models import sample
from models.refinement_fm import sample_from_source
from src.flow3d.evaluation.evaluate import encode
from src.flow3d.evaluation.metrics import chamfer_distance
from .cache import generation_seed


def sample_cascade(stage_one, stage_config, refinement, config, observations, mask, key):
    start = time.perf_counter()
    tokens_one = encode(stage_one, observations, mask)[0]
    source = sample(stage_one, stage_config, tokens_one, key, config.n_target_points)
    source.block_until_ready()
    middle = time.perf_counter()
    tokens_two = encode(refinement, observations, mask)[0]
    refined = sample_from_source(refinement, config, tokens_two, source)
    refined.block_until_ready()
    return source, refined, {"stage_one_seconds": middle - start,
                             "cascade_seconds": time.perf_counter() - start}


def evaluate_cascade(stage_one, stage_config, refinement, config, dataset, object_ids):
    records, first = [], None
    for object_id in object_ids:
        batch = dataset.batch("val", [(object_id, 0)])
        observations, mask, _ = batch_to_model_arrays(batch, width=config.input_pad_width)
        seed = generation_seed(config, "val", object_id, 0)
        if first is None:
            # Exclude first-use compilation from the reported cascade timings.
            # Warm up on the same observation without ground truth or matching.
            sample_cascade(stage_one, stage_config, refinement, config,
                           jax.device_put(observations), jax.device_put(mask), jax.random.key(seed))
        source, refined, timing = sample_cascade(
            stage_one, stage_config, refinement, config,
            jax.device_put(observations), jax.device_put(mask), jax.random.key(seed))
        source, refined = np.asarray(source), np.asarray(refined)
        for cloud in (source, refined):
            if cloud.shape != (config.n_target_points, 3) or not np.isfinite(cloud).all():
                raise FloatingPointError("cascade produced invalid full-cloud output")
        stage_metrics = chamfer_distance(source, batch.targets[0])
        refined_metrics = chamfer_distance(refined, batch.targets[0])
        records.append({"object_id": object_id, "view": 0, "generation_seed": seed,
                        "stage_one": stage_metrics, "refined": refined_metrics,
                        "chamfer_l1": refined_metrics["chamfer_l1"],
                        "chamfer_delta": refined_metrics["chamfer_l1"] - stage_metrics["chamfer_l1"],
                        **timing})
        if first is None:
            first = {"stage_one": source, "refined": refined}
    metrics = {name: float(np.mean([row[name] for row in records]))
               for name in ("chamfer_l1", "chamfer_delta", "stage_one_seconds", "cascade_seconds")}
    for stage in ("stage_one", "refined"):
        for name in ("chamfer_l1", "chamfer_l2", "prediction_to_target", "target_to_prediction"):
            metrics[f"{stage}_{name}"] = float(np.mean([row[stage][name] for row in records]))
    metrics["n_clouds"] = len(records)
    return metrics, records, first
