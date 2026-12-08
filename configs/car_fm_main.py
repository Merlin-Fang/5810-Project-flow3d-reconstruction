"""Main car configuration: all 5,677 training objects and their 8 released views."""

from .base import get_config as get_base_config


def get_config():
    config = get_base_config()
    config.variant = "car_fm_main"
    return config
