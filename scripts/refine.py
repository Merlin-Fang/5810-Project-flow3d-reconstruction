"""Explicit preparation/evaluation commands; this CLI never starts training."""

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def generate_source(stage_one, stage_config, config, dataset, split, object_id, view, seed):
    import jax
    import numpy as np
    from data_processing.batching import batch_to_model_arrays
    from models import sample
    from src.flow3d.evaluation.evaluate import encode

    batch = dataset.batch(split, [(object_id, view)])
    observations, mask, _ = batch_to_model_arrays(batch, width=config.input_pad_width)
    tokens = encode(stage_one, jax.device_put(observations), jax.device_put(mask))[0]
    source = np.asarray(sample(stage_one, stage_config, tokens, jax.random.key(seed), config.n_target_points))
    if source.shape != batch.targets[0].shape or not np.isfinite(source).all():
        raise FloatingPointError("invalid stage-one cache output")
    return source, batch.targets[0]


def benchmark_matching(config, dataset, cache, stage_one, stage_config):
    import numpy as np
    from src.flow3d.refinement.cache import _atomic_json, generation_seed

    count = int(config.refinement_cache.benchmark_clouds)
    if count < 3:
        raise ValueError("benchmark at least three representative full-size clouds")
    indices = np.linspace(0, len(dataset.train_ids) - 1, count, dtype=int)
    reports = []
    for index in indices:
        object_id = dataset.train_ids[index]
        seed = generation_seed(config, "train", object_id, 0)
        source, target = generate_source(stage_one, stage_config, config, dataset, "train", object_id, 0, seed)
        with tempfile.TemporaryDirectory() as temporary:
            payload, output = Path(temporary) / "clouds.npz", Path(temporary) / "result.json"
            np.savez(payload, source=source, target=target,
                     settings=np.array(json.dumps(config.matching.to_dict())),
                     subset_points=config.refinement_cache.exact_subset_points)
            subprocess.run([sys.executable, "-m", "src.flow3d.refinement.matching", str(payload), str(output)],
                           cwd=ROOT, check=True)
            result = json.loads(output.read_text())
        reports.append({"object_id": object_id, "view": 0, "generation_seed": seed, **result})
        print(json.dumps(reports[-1], indent=2), flush=True)
    report = {"cache_identity": cache.identity, "matching": config.matching.to_dict(),
              "clouds": reports, "settings_status": "measured; review quality before full cache",
              "memory_note": "isolated CPU worker peak RSS includes Python/SciPy baseline",
              "approximation": "sparse geometric candidates, conflict resolution, expansion, residual repair"}
    destination = cache.path / "matching_benchmark.json"
    _atomic_json(destination, report)
    print(f"Matching benchmark: {destination}", flush=True)


def prepare_cache(config, dataset, cache, stage_one, stage_config, *, limit=None):
    from src.flow3d.refinement.cache import generation_seed
    from src.flow3d.refinement.matching import match_points

    report_path = cache.path / "matching_benchmark.json"
    if not report_path.exists():
        raise ValueError("benchmark matching before generating the cache: scripts/refine.py benchmark")
    report = json.loads(report_path.read_text())
    if (report.get("cache_identity") != cache.identity or report.get("matching") != config.matching.to_dict()
            or len(report.get("clouds", [])) < 3
            or any(not r["assignment"]["valid_permutation"]
                   or r["assignment"]["n_points"] != config.n_target_points for r in report["clouds"])):
        raise ValueError("matching benchmark is incompatible or incomplete")
    # Remove a completion marker before writing any new entries. Interrupted
    # generation remains resumable but cannot be mistaken for a complete cache.
    (cache.path / "complete.json").unlink(missing_ok=True)
    entries = cache.training_entries()
    if limit is not None:
        entries = entries[:limit]
    generated = reused = 0
    for index, (object_id, view, seed_index) in enumerate(entries):
        path = cache.entry_path("train", object_id, view, seed_index)
        if path.exists():
            # A corrupt file is rejected explicitly, never silently reused.
            cache.load("train", object_id, view, seed_index)
            reused += 1
        else:
            seed = generation_seed(config, "train", object_id, view, seed_index)
            source, target = generate_source(stage_one, stage_config, config, dataset, "train", object_id, view, seed)
            permutation, statistics = match_points(source, target, config.matching)
            cache.save("train", object_id, view, seed_index, source, permutation, statistics)
            generated += 1
        if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(entries):
            print(f"Cache {index + 1:,}/{len(entries):,}: generated {generated:,}, reused {reused:,}", flush=True)
    if len(entries) == len(cache.training_entries()):
        cache.mark_complete()
    print(f"Cache directory: {cache.path}", flush=True)


def evaluate_run(run_dir):
    from ml_collections import ConfigDict
    import orbax.checkpoint as ocp
    from data_processing import PointCloudDataset
    from models import build_model
    from src.flow3d.refinement.evaluate import evaluate_cascade
    from src.flow3d.refinement.stage_one import load_stage_one
    from src.flow3d.training.logging import write_json
    from src.flow3d.training.checkpoints import restore_model_parameters

    run_dir = run_dir.expanduser().resolve()
    config = ConfigDict(json.loads((run_dir / "config.json").read_text()))
    if config.model_name != "refinement_fm":
        raise ValueError("evaluate requires a refinement run")
    dataset = PointCloudDataset.build(config)
    stage_one, stage_config, identity = load_stage_one(config, dataset)
    model = build_model(config)
    model.eval()
    manager = ocp.CheckpointManager(run_dir / "checkpoints/best",
                                  options=ocp.CheckpointManagerOptions(create=False, read_only=True))
    try:
        step = manager.latest_step()
        if step is None:
            raise FileNotFoundError("no best refinement checkpoint")
        restore_model_parameters(model, run_dir / "checkpoints/best" / str(step))
    finally:
        manager.close()
    metrics, records, _ = evaluate_cascade(stage_one, stage_config, model, config, dataset, dataset.val_ids)
    destination = run_dir / "validation_comparison.json"
    write_json(destination, {"checkpoint_step": step, "metrics": metrics, "per_cloud": records,
                             "stage_one_checkpoint": identity,
                             "stage_one_steps": config.stage_one.num_integration_steps,
                             "refinement_steps": config.num_integration_steps, "test_evaluated": False})
    print(json.dumps(metrics, indent=2))
    print(f"Comparison: {destination}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "benchmark", "cache", "evaluate"))
    parser.add_argument("--config", default="car_fm_refinement", choices=("car_fm_refinement",))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, help="prepare only this many entries, leaving a partial cache")
    parser.add_argument("--run-dir", type=Path, help="refinement run to evaluate")
    args = parser.parse_args(argv)
    if args.gpu < 0 or (args.limit is not None and args.limit < 1):
        parser.error("GPU must be nonnegative and limit must be positive")
    if args.command == "evaluate" and args.run_dir is None:
        parser.error("evaluate requires --run-dir")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_gpu_deterministic_ops" not in flags:
        os.environ["XLA_FLAGS"] = (flags + " --xla_gpu_deterministic_ops=true").strip()
    if args.command == "evaluate":
        evaluate_run(args.run_dir)
        return
    from data_processing import PointCloudDataset
    from scripts.main import prepare_config
    from src.flow3d.refinement.cache import RefinementCache
    from src.flow3d.refinement.stage_one import inspect_stage_one, load_stage_one
    config = importlib.import_module(f"configs.{args.config}").get_config()
    dataset = PointCloudDataset.build(config)
    config = prepare_config(config, dataset)
    _, identity = inspect_stage_one(config, dataset)
    if args.command == "check":
        from jax._src import xla_bridge
        if xla_bridge.backends_are_initialized():
            raise RuntimeError("readiness check initialized a JAX backend")
        print(json.dumps({"config": config.to_dict(), "stage_one_checkpoint": identity,
                          "training_cache_entries": len(dataset.pairs["train"]) * config.refinement_cache.seeds_per_observation,
                          "training_started": False}, indent=2))
        return
    cache = RefinementCache(config, dataset, identity, create=True)
    stage_one, stage_config, _ = load_stage_one(config, dataset)
    if args.command == "benchmark":
        benchmark_matching(config, dataset, cache, stage_one, stage_config)
    else:
        prepare_cache(config, dataset, cache, stage_one, stage_config, limit=args.limit)


if __name__ == "__main__":
    main()
