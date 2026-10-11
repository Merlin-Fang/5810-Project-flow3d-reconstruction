"""Shared 3D defaults; experiment configs depend directly on this file only."""

import os
from pathlib import Path

from ml_collections import ConfigDict


def get_config():
    config = ConfigDict()
    config.experiment = "flow3d_car"
    config.seed = 0
    config.in_dim = 3
    config.data_root = str(Path(os.environ.get("FLOW3D_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).expanduser().resolve())
    config.dataset_version = "cars_official_v1"
    config.verify_data = False  # True hashes all prepared arrays on opening.
    config.input_protocol = "released_partial_pcd"
    config.n_target_points = 16384
    config.n_gt_points = 16384
    config.batch_size = 8

    config.model_name = "cross_attn"
    config.coupling = "independent"
    config.embedding_dim = 256
    config.encoder = ConfigDict(dict(hidden_dim=256, num_layers=4, num_slices=64, num_heads=4))
    config.decoder = ConfigDict(dict(hidden_dim=256, num_layers=6, num_heads=4))
    config.num_integration_steps = 50

    config.num_epochs = 100
    config.learning_rate = 1e-4
    config.lr_schedule = "warmup_cosine"
    config.warmup_steps = 500
    config.eval_every_epochs = 5
    config.eval_n_points = 16384
    config.eval_n_clouds = 32
    config.eval_split = "val"
    config.n_show = 4
    config.n_gen = 16384
    config.run_name = "car_fm_main"
    config.use_wandb = True
    config.wandb_project = "flow3d-car"
    config.rolling_max_to_keep = 3
    config.permanent_max_to_keep = 10
    return config
