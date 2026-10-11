"""Baseline control for the 60,000-update token-count and width comparison."""

from .base import get_config as get_base_config


def get_config():
    config = get_base_config()
    config.variant = config.run_name = "car_fm_capacity_baseline"
    config.model_name = "ca_enc_fm"
    config.embedding_dim = 128
    config.encoder.hidden_dim = 128
    config.encoder.num_layers = 3
    config.encoder.num_slices = 32
    config.decoder.hidden_dim = 128
    config.decoder.num_layers = 4
    config.batch_size = 4
    # 45,416 training pairs / batch 4 = 11,354 updates per epoch;
    # six epochs allow the fixed 60,000-update budget to finish.
    config.num_steps = 60000
    config.num_epochs = 6
    config.target_run_minutes = None
    config.runtime_estimation_steps = 100
    config.input_pad_width = 2048
    config.learning_rate = 1e-4
    config.warmup_steps = 100
    config.end_learning_rate = 1e-5
    config.gradient_clip_norm = 1.0
    config.log_every_steps = 50
    config.num_visualizations = 5
    config.eval_seed = 2026
    config.num_integration_steps = 50
    config.eval_n_clouds = 100
    config.use_wandb = True
    config.rolling_max_to_keep = 2
    config.permanent_max_to_keep = 1
    return config
