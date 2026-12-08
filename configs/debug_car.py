"""Short runs using the same released inputs and full targets as the main config."""

from .base import get_config as get_base_config


def get_config():
    config = get_base_config()
    config.variant = config.run_name = "debug_car"
    config.embedding_dim = 128
    config.encoder.hidden_dim = 128
    config.encoder.num_layers = 3
    config.encoder.num_slices = 32
    config.decoder.hidden_dim = 128
    config.decoder.num_layers = 4
    config.batch_size = 2
    config.num_epochs = 1
    config.num_integration_steps = 50
    return config
