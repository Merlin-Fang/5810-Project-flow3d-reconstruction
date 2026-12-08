"""E2.2 differs from E2.1 only in the transformation of common Gaussian draws."""

from .car_fm_e2_standard import get_config as common_config


def get_config():
    c = common_config()
    c.experiment_id = c.run_name = c.variant = 'E2.2_anchor_patch'
    c.source_distribution = 'anchor'
    return c
