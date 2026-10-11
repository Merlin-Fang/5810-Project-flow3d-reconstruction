"""Adapt packed released scans to the FM's padded, masked batch interface."""

import numpy as np


def batch_to_model_arrays(batch, *, width=2048):
    """Preserve every scan/target point; padding is excluded by the returned mask."""
    from models.utils import pad_ragged

    lengths = np.asarray(batch.observation_lengths)
    if (batch.observations.shape != (1, int(lengths.sum()), 3)
            or np.any(lengths <= 0)
            or batch.targets.shape != (len(lengths), 16384, 3)):
        raise ValueError("invalid packed PCN batch or incomplete targets")
    scans = np.split(batch.observations[0], np.cumsum(lengths)[:-1])
    observations, mask = pad_ragged(scans, width=width, dim=3)
    targets = np.asarray(batch.targets, dtype=np.float32)
    if not np.isfinite(observations).all() or not np.isfinite(targets).all():
        raise ValueError("non-finite released coordinates")
    return observations, mask, targets
