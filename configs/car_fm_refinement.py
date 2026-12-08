"""Cached geometric refinement of the best pipeline-test checkpoint.

Architecture, initialization and optimizer settings are explicit overrides of base.
Cache preparation and training are separate, explicit commands.
"""

from pathlib import Path

from ml_collections import ConfigDict

from .base import get_config as get_base_config


def get_config():
    config = get_base_config()
    config.variant = config.run_name = "car_fm_refinement"
    config.model_name = "refinement_fm"
    config.coupling = "cached_permutation"
    config.embedding_dim = 128
    config.encoder.hidden_dim = 128
    config.encoder.num_layers = 3
    config.encoder.num_slices = 32
    config.decoder.hidden_dim = 128
    config.decoder.num_layers = 4
    config.batch_size = 4
    config.num_epochs = 3
    config.num_steps = 30000
    config.target_run_minutes = 60.0
    config.runtime_estimation_steps = 100
    config.input_pad_width = 2048
    config.learning_rate = 1e-4
    config.warmup_steps = 100
    config.end_learning_rate = 1e-5
    config.gradient_clip_norm = 1.0
    config.log_every_steps = 50
    config.num_visualizations = 5
    config.eval_n_clouds = 8
    config.eval_seed = 2026
    config.num_integration_steps = 50
    config.use_wandb = True
    config.rolling_max_to_keep = 2
    config.permanent_max_to_keep = 1
    root = Path(__file__).resolve().parents[1]
    config.stage_one = ConfigDict(dict(
        run_dir=str(root / "runs/car_fm_pipeline_test_20261011_025831_715591"),
        checkpoint_group="best",
        expected_step=58608,
        num_integration_steps=50,
    ))
    config.refinement_cache = ConfigDict(dict(
        root=str(root / "runs/refinement_cache/car_fm_pipeline_test_best"),
        seeds_per_observation=1,
        train_seed=71001,
        validation_seed=81001,
        benchmark_clouds=3,
        exact_subset_points=256,
    ))
    # Provisional settings: benchmark real stage-one clouds before caching.
    # Dense assignment is restricted to tiny residuals and benchmark subsets.
    config.matching = ConfigDict(dict(
        method="sparse_candidates_v2",
        initial_candidates=16,
        max_candidates=128,
        residual_exact_limit=256,
        swap_candidates=16,
        swap_passes=2,
    ))
    config.permanent_every_evals = 1
    return config
