"""PCN training CLI. GPU selection happens before importing JAX/Flax."""

import argparse
import importlib
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def prepare_config(config, dataset):
    defaults = dict(input_pad_width=2048, end_learning_rate=1e-5,
                    gradient_clip_norm=1.0, log_every_steps=50,
                    num_visualizations=5, eval_seed=2026, runtime_estimation_steps=100)
    for name, value in defaults.items():
        if name not in config:
            config[name] = value
    refinement = config.model_name == "refinement_fm"
    if config.model_name not in {"ca_enc_fm", "cross_attn", "refinement_fm", "set_pool_fm", "slice_attn_fm", "patch_fm"} or config.in_dim != 3:
        raise ValueError("this trainer supports the 3D ca_enc_fm model")
    if (config.n_target_points != 16384 or config.n_gt_points != 16384
            or config.input_protocol != "released_partial_pcd"
            or config.coupling != ("cached_permutation" if refinement else "independent")):
        raise ValueError("use released PCN inputs, full targets, and the model's supported coupling")
    if refinement:
        if config.refinement_cache.seeds_per_observation < 1:
            raise ValueError("seeds_per_observation must be positive")
        if any(config.get(name, False) for name in ("augment", "augmentation", "augmentations")):
            raise ValueError("refinement augmentations require joint C/Q/target transforms; disable them")
        from src.flow3d.refinement.stage_one import inspect_stage_one
        inspect_stage_one(config, dataset)
    if config.model_name == 'patch_fm':
        from models.patch_anchor import resolve_geometry
        resolve_geometry(config)
        if (config.patch.n_anchors,config.patch.patches_per_cloud,config.patch.points_per_patch)!=(64,8,256):
            raise ValueError('formal E2 requires 64 inference anchors, K=8, M=256')
    for name in ("batch_size", "num_epochs", "num_integration_steps", "log_every_steps"):
        if config[name] < 1:
            raise ValueError(f"{name} must be positive")
    seeds = config.refinement_cache.seeds_per_observation if refinement else 1
    epoch_steps = math.ceil(len(dataset.pairs["train"]) * seeds / config.batch_size)
    config.num_steps = min(config.get("num_steps", epoch_steps * config.num_epochs), epoch_steps * config.num_epochs)
    if config.num_visualizations < 2 or config.num_steps < config.num_visualizations:
        raise ValueError("need at least two visualizations and at least that many updates")
    if not 0 <= config.warmup_steps < config.num_steps:
        raise ValueError("warmup_steps must be smaller than num_steps")
    if not 1 <= config.eval_n_clouds <= len(dataset.val_ids) or config.eval_split != "val":
        raise ValueError("training evaluation must use the official validation split")
    if config.get("target_run_minutes") is not None:
        if config.target_run_minutes <= 0 or not math.isfinite(config.target_run_minutes):
            raise ValueError("target_run_minutes must be a positive planning estimate")
        if not 20 <= config.runtime_estimation_steps < config.num_steps:
            raise ValueError("runtime_estimation_steps must be at least 20 and smaller than num_steps")
    if max(int(max(dataset.offsets[s][1:] - dataset.offsets[s][:-1])) for s in dataset.ids) > config.input_pad_width:
        raise ValueError("input_pad_width would truncate an official scan")
    if not config.run_name or Path(config.run_name).name != config.run_name or config.run_name in {".", ".."}:
        raise ValueError("run_name must be a directory name")
    return config


def main(argv=None):
    started_at = time.monotonic()
    parser = argparse.ArgumentParser(description="Single-GPU ca_enc_fm training on released PCN car pairs.")
    parser.add_argument("--config", default="car_fm_pipeline_test",
                        choices=("car_fm_pipeline_test", "car_fm_capacity_baseline",
                                 "car_fm_more_tokens", "car_fm_wider", "car_fm_refinement",
                                 "car_fm_small", "car_fm_main", "debug_car",
                                 "car_fm_e1_set_pool", "car_fm_e1_slice_attention",
                                 "car_fm_e2_standard", "car_fm_e2_anchor"))
    parser.add_argument("--gpu", type=int, help="physical NVIDIA GPU index, e.g. --gpu 1; set before JAX imports")
    parser.add_argument("--run-name")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--resume", type=Path, help="resume the saved config and latest complete state in this run")
    parser.add_argument("--target-minutes", type=float,
                        help="estimate a step count for this duration after warmup; never enforce a time limit")
    parser.add_argument("--check", action="store_true", help="check dependencies, config, and real batches; do not initialize a GPU or train")
    args = parser.parse_args(argv)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if args.gpu is not None:
        if args.gpu < 0:
            parser.error("--gpu must be a nonnegative physical device index")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    elif not args.check:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_gpu_deterministic_ops" not in flags:
        os.environ["XLA_FLAGS"] = (flags + " --xla_gpu_deterministic_ops=true").strip()

    from data_processing import PointCloudDataset
    from src.flow3d.training.logging import dependency_versions
    if args.resume:
        if args.run_name is not None or args.num_steps is not None or args.target_minutes is not None:
            parser.error("resume uses the saved settings; do not override run name or training budget")
        import json
        from ml_collections import ConfigDict
        config = ConfigDict(json.loads((args.resume / "config.json").read_text()))
    else:
        config = importlib.import_module(f"configs.{args.config}").get_config()
    if args.run_name is not None:
        config.run_name = args.run_name
    if args.num_steps is not None:
        config.num_steps = args.num_steps
        config.target_run_minutes = None
    if args.target_minutes is not None:
        if args.num_steps is not None:
            parser.error("choose either --num-steps or --target-minutes")
        config.target_run_minutes = args.target_minutes
    versions = dependency_versions()
    if config.use_wandb:
        from importlib import metadata as import_metadata
        versions["wandb"] = import_metadata.version("wandb")
    if config.model_name in {"set_pool_fm", "slice_attn_fm", "patch_fm"}:
        if tuple(config.get("data_splits", ())) != ("train", "val"):
            raise ValueError("E1 must explicitly load train/validation only")
        from data_processing.dataset import protect_official_test_split
        protect_official_test_split(config.data_root)
        if config.model_name=='patch_fm' and not args.check:
            expected=2 if config.source_distribution=='standard' else 3
            if args.gpu!=expected:raise ValueError(f'formal {config.experiment_id} requires physical --gpu {expected}')
    dataset = PointCloudDataset.build(config)
    config = prepare_config(config, dataset)
    if args.check:
        import numpy as np
        from data_processing.batching import batch_to_model_arrays
        for split, pairs in (("train", [(dataset.train_ids[0], 0), (dataset.train_ids[1], 7)]),
                             ("val", [(dataset.val_ids[0], 0)])):
            batch = dataset.batch(split, pairs)
            clouds, mask, targets = batch_to_model_arrays(batch, width=config.input_pad_width)
            for index, (object_id, view) in enumerate(pairs):
                example = dataset.example(split, object_id, view=view)
                np.testing.assert_array_equal(clouds[index, mask[index]], example.observation)
                np.testing.assert_array_equal(targets[index], example.target)
            print(f"{split}: observations {clouds.shape}, mask {mask.shape}, targets {targets.shape}; exact source geometry preserved")
        from jax._src import xla_bridge
        if xla_bridge.backends_are_initialized():
            raise RuntimeError("--check unexpectedly initialized a JAX backend")
        print(f"Prepared data: {dataset.path}")
        print(f"Training pairs: {len(dataset.pairs['train']):,}; validation cars: {len(dataset.val_ids)}")
        print(f"Config: {args.config}; provisional steps: {config.num_steps:,}; snapshots: {config.num_visualizations}")
        if config.get("target_run_minutes") is not None:
            print(f"Runtime target: approximately {config.target_run_minutes:g} minutes; step count estimated after {config.runtime_estimation_steps} updates, no time cutoff")
        print(f"Dependencies: {versions}")
        print("Readiness checks passed. No GPU initialized, run directory created, or training started.")
        return
    from src.flow3d.training.trainer import run
    run(config, dataset, runs_root=args.runs_dir, started_at=started_at, resume_dir=args.resume)


if __name__ == "__main__":
    main()
