"""E1.1: fixed-update car baseline with one generated-set pooling block."""

from pathlib import Path
from .car_fm_capacity_baseline import get_config as baseline_config


def get_config():
    config = baseline_config()
    config.experiment_id = "E1.1_set_pool"
    config.run_name = config.variant = "E1.1_set_pool"
    config.model_name = "set_pool_fm"
    config.decoder.pool_dim = 128
    config.data_splits = ("train", "val")
    config.eval_n_clouds = 8
    config.eval_seed_protocol = "object_hash_v1"
    config.final_e1_evaluation = True
    config.e1_baseline_run = str(Path(__file__).resolve().parents[1] / "runs/car_fm_capacity_baseline_20261011_174741_628752")
    config.e1_baseline_step = 60000
    config.permanent_every_evals = 1
    # Preserve W&B artifacts locally; online transfer was rejected by approval review.
    config.wandb_mode = "offline"
    return config
