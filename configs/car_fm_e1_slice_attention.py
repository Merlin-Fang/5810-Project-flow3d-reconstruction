"""E1.2: matched E1.1 protocol with one generated-point slice block."""

from .car_fm_e1_set_pool import get_config as pool_config


def get_config():
    config = pool_config()
    config.experiment_id = "E1.2_slice_attention"
    config.run_name = config.variant = "E1.2_slice_attention"
    config.model_name = "slice_attn_fm"
    del config.decoder.pool_dim
    config.decoder.interaction_slices = 32
    return config
