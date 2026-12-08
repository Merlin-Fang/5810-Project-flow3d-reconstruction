"""Smaller FM configuration for initial experiments."""

from .base import get_config as get_base_config


def get_config():
    config = get_base_config()
    config.variant = config.run_name = "car_fm_small"
    config.embedding_dim = 128
    config.encoder.hidden_dim = 128
    config.encoder.num_layers = 3
    config.encoder.num_slices = 32
    config.decoder.hidden_dim = 128
    config.decoder.num_layers = 4
    return config
